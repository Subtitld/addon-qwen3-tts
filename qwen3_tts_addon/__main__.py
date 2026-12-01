"""Qwen3-TTS add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
Offline text-to-speech with Alibaba's Qwen3-TTS (Apache-2.0), in ten
languages at 24 kHz: by nine built-in speakers (the CustomVoice model), or in
the speaker's own voice, cloned from the clip Subtitld cuts from the video
(the Base model). Serves `tts.synthesize`. audio.cpp runs the models
(engine.py). Each model, about 2.8 GB as audio.cpp's GGUF, downloads when a
line first needs it (download.py); after that nothing leaves the machine.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:qwen3-tts]` and surfaces.

Options (the host sets them from Configure as QWEN3_TTS_<KEY>)
--------------------------------------------------------------
threads: 0 for automatic; voice_ref_audio and voice_ref_text: a clone
reference, and its transcript, to fall back on. A request's `instruct` is a
style instruction for a built-in speaker.

Limits
------
One line at a time. A cancel stops a line before or after audio.cpp speaks
it (not halfway), or stops the download (which resumes on the next request).
Without the clip's transcript, the clone is made from the speaker embedding
alone, which is less close.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path

from qwen3_tts_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from qwen3_tts_addon import download, engine, tls, voices

ADDON_VERSION = __version__

ERR_MODEL_MISSING = 'model_missing'
ERR_UNSUPPORTED_VOICE = 'unsupported_voice'
ERR_BAD_PARAMS = 'bad_params'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'

# No space left on the device, or over the user's disk quota.
_DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, 'EDQUOT', 122)}


log = logging.getLogger('qwen3_tts_addon')


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`, so nothing else can write a
    stray line into the protocol. Falls back to the Python-level swap if the
    fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _options() -> dict:
    try:
        threads = max(0, min(256, int(float(_env('QWEN3_TTS_THREADS') or 0))))
    except ValueError:
        threads = 0
    return {
        'threads': threads,
        'voice_ref_audio': _env('QWEN3_TTS_VOICE_REF_AUDIO'),
        'voice_ref_text': ' '.join(_env('QWEN3_TTS_VOICE_REF_TEXT').split()),
    }


def _seed(params: dict) -> int | None:
    """The request's seed; without one, each line draws its own, as before."""
    try:
        return int(params['seed']) & 0x7FFFFFFF if params.get('seed') is not None else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()
_work_lock = threading.Lock()  # one line, or one download, at a time


def _megabytes(count: int) -> str:
    return f'{count / 1e6:,.0f} MB'


def _ensure_files(state: _Request, variant: str) -> None:
    pins = [engine.pin(variant)]
    todo = download.missing(pins, engine.revision())
    if not todo:
        return
    total = sum(pin['size'] for pin in todo)
    what = 'the Qwen3-TTS model for cloning' if variant == 'base' else 'the Qwen3-TTS model'
    message = f'Downloading {what} ({_megabytes(total)})...'
    _emit_progress(state.req_id, 0.0, message)
    last = [0.0]

    def progress(done: int, total_bytes: int) -> None:
        now = time.monotonic()
        if now - last[0] >= 0.25 or done >= total_bytes:
            last[0] = now
            _emit_progress(state.req_id, 0.85 * done / max(1, total_bytes), message)

    started = time.monotonic()
    download.ensure(pins, engine.pins()['repo'], engine.revision(), progress, state.cancel.is_set)
    log.info('downloaded %s in %.1fs', _megabytes(total), time.monotonic() - started)


def _clone_reference(params: dict, options: dict) -> tuple[str, str]:
    """(clip, transcript) for a cloned line: the host's, else the configured fallback."""
    sent = str(params.get('voice_ref_audio') or '').strip()
    if sent:
        return sent, ' '.join(str(params.get('voice_ref_text') or '').split())
    if options['voice_ref_audio']:
        return options['voice_ref_audio'], options['voice_ref_text']
    raise _AddonError(ERR_BAD_PARAMS,
                      "The speaker's own voice needs a clip of the speaker, and Subtitld sent none. "
                      "Turn on the original voice for this speaker, pick a fallback reference clip "
                      "in Configure, or pick another voice.")


def _handle_synthesize(state: _Request, params: dict) -> None:
    req_id = state.req_id
    text = ' '.join(str(params.get('text') or '').split())
    output_path = params.get('output_path')
    if not text:
        _emit_error(req_id, ERR_BAD_PARAMS, 'text is empty')
        return
    if not isinstance(output_path, str) or not output_path.strip():
        _emit_error(req_id, ERR_BAD_PARAMS, 'output_path is required')
        return
    options = _options()
    try:
        voice = voices.BY_ID.get(str(params.get('voice') or ''))
        if voice is None:
            raise _AddonError(ERR_UNSUPPORTED_VOICE, f'unknown voice {params.get("voice")!r}')
        language = voices.language_code(params.get('language'))
        clone = voice.id == voices.CLONE
        reference = transcript = ''
        if clone:
            reference, transcript = _clone_reference(params, options)
            if not os.path.isfile(reference):
                raise _AddonError(ERR_BAD_PARAMS, f'The reference clip is missing: {reference}')
    except _AddonError as exc:
        _emit_error(req_id, exc.code, exc.message)
        return
    seed = _seed(params)
    threads = options['threads'] or engine.default_threads()
    instruct = ' '.join(str(params.get('instruct') or '').split())

    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        if state.cancel.is_set():
            raise download.Cancelled()
        with _work_lock:
            _ensure_files(state, voice.variant)
            if state.cancel.is_set():
                raise download.Cancelled()
            swapping = engine._loaded is None or engine._loaded.variant != voice.variant
            _emit_progress(req_id, 0.87, 'Loading Qwen3-TTS...' if swapping else 'Speaking...')
            log.info('synthesize %s: voice=%s language=%s seed=%s threads=%d transcript=%s chars=%d',
                     req_id, voice.id, language or 'auto', seed, threads,
                     ('yes' if transcript else 'no') if clone else '-', len(text))
            speech = engine.synthesize(text, Path(output_path),
                                       speaker=None if clone else voice.speaker,
                                       reference=Path(reference) if clone else None,
                                       transcript=transcript if clone else None,
                                       language=language, instruct='' if clone else instruct,
                                       seed=seed, threads=threads, cancel=state.cancel)
        log.info('synthesize %s: %.2fs of audio in %.2fs', req_id, speech.duration_sec, speech.seconds)
        outcome = ('result', {
            'path': output_path,
            'duration_sec': round(speech.duration_sec, 3),
            'sample_rate': speech.sample_rate,
            'channels': 1,
            'voice': voice.id,
        })
    except download.Cancelled:
        log.info('synthesize %s: cancelled', req_id)
        outcome = ('error', ERR_CANCELLED, 'cancelled', False)
    except download.DownloadError as exc:
        log.warning('synthesize %s: download failed: %s', req_id, exc)
        outcome = ('error', ERR_NETWORK, f'Could not download the model: {exc}', True)
    except engine.UnreadableReference as exc:
        log.warning('synthesize %s: %s', req_id, exc)
        outcome = ('error', ERR_BAD_PARAMS, str(exc), False)
    except engine.EngineError as exc:
        log.warning('synthesize %s failed: %s', req_id, exc)
        outcome = ('error', ERR_INTERNAL, str(exc), False)
    except OSError as exc:
        log.exception('synthesize %s failed', req_id)
        if getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
            outcome = ('error', ERR_DISK_FULL, f'Out of disk space: {exc}', False)
        else:
            outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)
    except Exception as exc:  # noqa: BLE001 — every path must end in one terminal frame
        log.exception('synthesize %s failed', req_id)
        outcome = ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)

    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _spawn(req_id: str, target, *args) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, *args)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'qwen3-tts-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [{
            'task': 'tts.synthesize',
            'languages': list(voices.LANGUAGES),
            'voices': voices.manifest_voices(),
            'voice_clone': True,
        }],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == 'tts.synthesize':
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('tts.synthesize without id')
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_synthesize, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Check what the frozen bundle needs, without the network or a model.

    audio.cpp must load with Qwen3-TTS in it, a reference clip must read,
    and the TLS and hashing modules the downloads use must be there.
    """
    import array
    import hashlib
    import math
    import ssl
    import tempfile
    import wave

    families = engine.families()
    if 'qwen3_tts' not in families:
        raise SystemExit(f'audio.cpp has no qwen3_tts family, only {families}')
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / 'tone.wav'
        pcm = array.array('h', (int(9000 * math.sin(2 * math.pi * 220 * i / 16000)) for i in range(16000)))
        with wave.open(str(clip), 'wb') as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(pcm.tobytes())
        frames = engine.reference_samples(clip).frames
    report = {
        'ok': True,
        'version': ADDON_VERSION,
        'runtime': engine.runtime_version(),
        'families': families,
        'threads': engine.default_threads(),
        'frames': frames,
        'voices': len(voices.VOICES),
        'openssl': ssl.OPENSSL_VERSION,
        'sha256': hashlib.sha256(b'').hexdigest()[:8],
        'ca_bundle': os.environ.get('SSL_CERT_FILE', ''),
    }
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'qwen3-tts-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(_env('QWEN3_TTS_ADDON_LOG_LEVEL') or 'INFO').upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('qwen3-tts-addon %s on %s %s, python %s',
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        stopped = _stop_workers()
    if not stopped:
        # A worker is still inside audio.cpp (a line, or loading the model).
        # Normal teardown could free what it is using, so leave without it.
        log.warning('a synthesis is still running; exiting without cleanup')
        try:
            sys.stderr.flush()
        finally:
            os._exit(rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
