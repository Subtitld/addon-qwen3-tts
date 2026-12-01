"""Qwen3-TTS for the add-on: the model files, audio.cpp, and a line spoken.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Runtime
-------
Speech is made by audio.cpp (Apache-2.0), a ggml runtime that runs Qwen3-TTS
natively (the talker, the code predictor, the speech tokenizer and decoder,
and the speaker encoder for cloning), through its C API with ctypes:
build/assets/audiocpp/ from source, `audiocpp/` inside the frozen bundle.
tools/build_native.py builds it with only Qwen3-TTS in. A cancel stops a line
between lines: audio.cpp gives no way to stop one halfway.

Models
------
Qwen3-TTS-12Hz 1.7B as audio.cpp's GGUFs, in 8-bit (Q8_0): CustomVoice
(2.8 GB), which speaks the nine built-in speakers, and Base (2.7 GB), which
clones; each is fetched when a line first needs it (download.py), at a pinned
revision of audio.cpp's model repository, checked against its sha256. One is
loaded at a time: a line for the other model swaps them.

Cloning
-------
A cloned line hands audio.cpp the speaker's clip as float samples, with its
transcript when there is one; without, audio.cpp clones from the speaker
embedding alone (x_vector_only_mode).
"""

from __future__ import annotations

import array
import ctypes
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from qwen3_tts_addon import download

log = logging.getLogger('qwen3_tts_addon.engine')

_PACKAGE = Path(__file__).resolve().parent
_PINS_FILE = _PACKAGE / 'pins.json'
_pins: dict | None = None

SAMPLE_RATE = 24000
REFERENCE_RATE = 16000
HAIKU = sys.platform.startswith('haiku')

class EngineError(Exception):
    """audio.cpp failed, or could not be loaded; the message says why."""


class UnreadableReference(EngineError):
    """The clone reference is not audio this add-on can read."""


Cancelled = download.Cancelled


def pins() -> dict:
    global _pins
    if _pins is None:
        _pins = json.loads(_PINS_FILE.read_text(encoding='utf-8'))
    return _pins


def revision() -> str:
    return pins()['revision']


VARIANTS = ('customvoice', 'base')


def pin(variant: str) -> dict:
    return pins()['files'][variant]


def model_path(variant: str) -> Path:
    return download.local_path(pin(variant), revision())


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------
def _cpu_list(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(','):
        if '-' in part:
            low, high = part.split('-')
            cpus.extend(range(int(low), int(high) + 1))
        elif part:
            cpus.append(int(part))
    return cpus


def performance_cores() -> int:
    """Physical performance cores of a hybrid CPU; 0 when not hybrid or not known.

    The slower efficiency cores hold every step back: on a 13th-gen Intel with 8
    performance and 8 efficiency cores, 8 threads are faster than 16.
    """
    try:
        if sys.platform.startswith('linux'):
            cpus = _cpu_list(Path('/sys/devices/cpu_core/cpus').read_text())
            siblings = Path(f'/sys/devices/system/cpu/cpu{cpus[0]}/topology/thread_siblings_list')
            return max(1, len(cpus) // max(1, len(_cpu_list(siblings.read_text()))))
        if sys.platform == 'darwin':
            out = subprocess.run(['sysctl', '-n', 'hw.perflevel0.physicalcpu', 'hw.perflevel1.physicalcpu'],
                                 capture_output=True, text=True, timeout=5)
            counts = [int(line) for line in out.stdout.split()]
            return counts[0] if len(counts) == 2 and counts[1] > 0 else 0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return 0


def default_threads() -> int:
    """Performance cores, else one per core, at most 8.

    One per core is half the logical CPUs, except on a Mac: Apple Silicon has
    no hyper-threading.
    """
    logical = os.cpu_count() or 2
    cores = performance_cores() or (logical if sys.platform == 'darwin' else max(1, logical // 2))
    return max(1, min(8, cores))



def _find_ffmpeg() -> str | None:
    for candidate in ((os.environ.get('SUBTITLD_FFMPEG_EXECUTABLE') or '').strip(),
                      (os.environ.get('FFMPEG_EXECUTABLE') or '').strip()):
        if candidate and (os.path.isfile(candidate) or shutil.which(candidate)):
            return candidate
    return shutil.which('ffmpeg')




# ---------------------------------------------------------------------------
# The clone reference
# ---------------------------------------------------------------------------
# Haiku's fork() fails once a model has run (it reserves room to copy what it
# wrote), and its posix_spawn forks too as soon as it has file actions to
# carry out. So on Haiku a shell is spawned with none, sets up ffmpeg's
# files itself and becomes ffmpeg.
_HAIKU_SCRIPT = 'err=$1; shift; exec "$@" </dev/null >/dev/null 2>"$err"'


def _run_ffmpeg(cmd: list[str]) -> tuple[int, str]:
    """Run ffmpeg to the end: its exit code and the end of what it wrote on stderr."""
    if HAIKU:
        with tempfile.TemporaryDirectory(prefix='ffmpeg-') as folder:
            err = os.path.join(folder, 'errors.txt')
            pid = os.posix_spawn('/bin/sh', ['sh', '-c', _HAIKU_SCRIPT, 'sh', err, *cmd], os.environ)
            _, status = os.waitpid(pid, 0)
            with open(err, encoding='utf-8', errors='replace') as f:
                return os.waitstatus_to_exitcode(status), f.read()
    startupinfo = None
    if sys.platform == 'win32':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, startupinfo=startupinfo)
    return done.returncode, done.stderr.decode('utf-8', 'replace')


@dataclass
class Clip:
    samples: array.array   # float32, channels interleaved
    rate: int
    channels: int

    @property
    def frames(self) -> int:
        return len(self.samples) // self.channels


def reference_samples(path: Path) -> Clip:
    """The clip as float samples. audio.cpp resamples and mixes it down itself,
    so a 16-bit PCM WAV (Subtitld's own clips are) is read as it is, with the
    standard library. Anything else goes through ffmpeg, to 16 kHz mono."""
    clip = None
    try:
        with wave.open(str(path), 'rb') as wav:
            if wav.getsampwidth() == 2 and wav.getnchannels() in (1, 2):
                pcm = array.array('h', wav.readframes(wav.getnframes()))
                if sys.byteorder == 'big':
                    pcm.byteswap()
                clip = (pcm, wav.getframerate(), wav.getnchannels())
    except (wave.Error, EOFError, OSError):
        pass
    if clip is None:
        ffmpeg = _find_ffmpeg()
        if not ffmpeg:
            raise UnreadableReference(f'The reference {path.name} is not a 16-bit WAV file, and no ffmpeg '
                                      f'was found to convert it. Use a WAV file.')
        with tempfile.TemporaryDirectory(prefix='qwen3-tts-ref-') as folder:
            raw = Path(folder) / 'clip.raw'
            code, errors = _run_ffmpeg([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                                        '-i', str(path), '-vn', '-ac', '1', '-ar', str(REFERENCE_RATE),
                                        '-f', 's16le', '-c:a', 'pcm_s16le', str(raw)])
            data = raw.read_bytes() if raw.is_file() else b''
        if code != 0 or not data:
            tail = ' / '.join(errors.strip().splitlines()[-3:])
            raise UnreadableReference(f'Could not read the reference {path.name}: {tail or "no audio"}')
        pcm = array.array('h', data[:len(data) // 2 * 2])
        if sys.byteorder == 'big':
            pcm.byteswap()
        clip = (pcm, REFERENCE_RATE, 1)
    pcm, rate, channels = clip
    if len(pcm) // channels < rate // 2:
        raise UnreadableReference(f'The reference {path.name} is shorter than half a second.')
    return Clip(array.array('f', (s / 32768.0 for s in pcm)), rate, channels)


# ---------------------------------------------------------------------------
# audio.cpp's C API (include/audiocpp.h)
# ---------------------------------------------------------------------------
LIBRARY = {'linux': 'libaudiocpp.so.0', 'darwin': 'libaudiocpp.0.dylib', 'win32': 'audiocpp.dll'}
ABI_MAJOR = 0

OK = 0
ERR_OUT_OF_MEMORY = 5
ERR_CANCELLED = 8

_LOG_LEVELS = {1: logging.DEBUG, 2: logging.DEBUG, 3: logging.WARNING, 4: logging.ERROR}


class _BackendConfig(ctypes.Structure):
    _fields_ = [('backend', ctypes.c_char_p), ('device', ctypes.c_int), ('threads', ctypes.c_int)]


class _ModelConfig(ctypes.Structure):
    _fields_ = [('family_hint', ctypes.c_char_p), ('config_id', ctypes.c_char_p),
                ('weight_id', ctypes.c_char_p), ('model_spec_override', ctypes.c_char_p)]


_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


def runtime_dir() -> Path:
    """Where audio.cpp is: $QWEN3_TTS_AUDIOCPP_DIR, the frozen bundle's, or build/assets/audiocpp/."""
    override = (os.environ.get('QWEN3_TTS_AUDIOCPP_DIR') or '').strip()
    if override:
        return Path(os.path.expanduser(override))
    if getattr(sys, 'frozen', False):
        return Path(getattr(sys, '_MEIPASS', Path(sys.executable).parent)) / 'audiocpp'
    return _PACKAGE.parent / 'build' / 'assets' / 'audiocpp'


_lib = None
_log_callback = None  # kept alive for as long as the library may call it


def _on_log(level: int, text: bytes, _user) -> None:
    message = (text or b'').decode('utf-8', 'replace').rstrip()
    if message:
        log.log(_LOG_LEVELS.get(level, logging.DEBUG), 'audio.cpp: %s', message)


def load_library():
    """audio.cpp's C library, loaded once, with its functions typed."""
    global _lib, _log_callback
    if _lib is not None:
        return _lib
    folder = runtime_dir()
    path = folder / LIBRARY.get(sys.platform, LIBRARY['linux'])
    if not path.is_file():
        raise EngineError(f'audio.cpp is missing: no {path}')
    if sys.platform == 'win32':
        os.add_dll_directory(str(folder))
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise EngineError(f'could not load {path.name}: {exc}') from exc

    c = ctypes
    handle = c.POINTER(c.c_void_p)
    signatures = {
        'audiocpp_abi_version': (c.c_uint32, []),
        'audiocpp_build_version': (c.c_char_p, []),
        'audiocpp_last_error': (c.c_char_p, []),
        'audiocpp_log_set': (None, [_LOG_CALLBACK, c.c_void_p]),
        'audiocpp_registry_create': (c.c_int, [c.c_char_p, handle]),
        'audiocpp_registry_free': (None, [c.c_void_p]),
        'audiocpp_registry_family_count': (c.c_size_t, [c.c_void_p]),
        'audiocpp_registry_family': (c.c_int, [c.c_void_p, c.c_size_t, c.POINTER(c.c_char_p)]),
        'audiocpp_options_create': (c.c_void_p, []),
        'audiocpp_options_set': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p]),
        'audiocpp_options_free': (None, [c.c_void_p]),
        'audiocpp_model_load': (c.c_int, [c.c_void_p, c.c_char_p, c.POINTER(_ModelConfig), c.c_void_p, handle]),
        'audiocpp_model_free': (None, [c.c_void_p]),
        'audiocpp_session_create': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p, c.POINTER(_BackendConfig),
                                              c.c_void_p, handle]),
        'audiocpp_session_free': (None, [c.c_void_p]),
        'audiocpp_session_run': (c.c_int, [c.c_void_p, c.c_void_p, handle]),
        'audiocpp_request_create': (c.c_void_p, []),
        'audiocpp_request_free': (None, [c.c_void_p]),
        'audiocpp_request_set_text': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p]),
        'audiocpp_request_set_option': (c.c_int, [c.c_void_p, c.c_char_p, c.c_char_p]),
        'audiocpp_request_set_voice_audio': (c.c_int, [c.c_void_p, c.POINTER(c.c_float), c.c_size_t,
                                                       c.c_int, c.c_int]),
        'audiocpp_result_free': (None, [c.c_void_p]),
        'audiocpp_result_audio': (c.c_int, [c.c_void_p, c.POINTER(c.POINTER(c.c_float)), c.POINTER(c.c_size_t),
                                            c.POINTER(c.c_int), c.POINTER(c.c_int)]),
    }
    for name, (restype, argtypes) in signatures.items():
        try:
            function = getattr(lib, name)
        except AttributeError as exc:
            raise EngineError(f'{path.name} has no {name}: not the build tools/build_native.py makes') from exc
        function.restype = restype
        function.argtypes = argtypes
    abi = lib.audiocpp_abi_version()
    if abi >> 16 != ABI_MAJOR:
        raise EngineError(f'{path.name} has C ABI {abi >> 16}.{(abi >> 8) & 0xFF}, the add-on needs {ABI_MAJOR}.x')
    _log_callback = _LOG_CALLBACK(_on_log)
    lib.audiocpp_log_set(_log_callback, None)
    _lib = lib
    return lib


def runtime_version() -> str:
    lib = load_library()
    abi = lib.audiocpp_abi_version()
    return f'audio.cpp {lib.audiocpp_build_version().decode()} (C ABI {abi >> 16}.{(abi >> 8) & 0xFF})'


def families() -> list[str]:
    """The model families this build of audio.cpp has; ['qwen3_tts'] for ours."""
    lib = load_library()
    registry = ctypes.c_void_p()
    _check(lib, lib.audiocpp_registry_create(None, ctypes.byref(registry)), 'registry')
    try:
        names = []
        for index in range(lib.audiocpp_registry_family_count(registry)):
            name = ctypes.c_char_p()
            _check(lib, lib.audiocpp_registry_family(registry, index, ctypes.byref(name)), 'registry')
            names.append(name.value.decode())
        return names
    finally:
        lib.audiocpp_registry_free(registry)


def _check(lib, status: int, what: str) -> None:
    if status == OK:
        return
    detail = (lib.audiocpp_last_error() or b'').decode('utf-8', 'replace')
    if status == ERR_CANCELLED:
        raise Cancelled()
    if status == ERR_OUT_OF_MEMORY:
        raise MemoryError(f'{what}: {detail}')
    raise EngineError(f'{what}: {detail}')


# ---------------------------------------------------------------------------
# Loading and synthesis
# ---------------------------------------------------------------------------
@dataclass
class Loaded:
    lib: object
    registry: ctypes.c_void_p
    model: ctypes.c_void_p
    session: ctypes.c_void_p
    threads: int
    variant: str = ''


_loaded: Loaded | None = None

# Encoded reference clips the Base session keeps, so a speaker's next line
# skips encoding its clip again. A dub alternates between a few speakers.
PROMPT_CACHE_SLOTS = 8


def load(path: Path, threads: int = 0, variant: str = 'customvoice') -> Loaded:
    """Qwen3-TTS from the GGUF file at `path`, in a session on the CPU."""
    lib = load_library()
    threads = threads if threads > 0 else default_threads()
    registry, model, session = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    options = lib.audiocpp_options_create()
    try:
        _check(lib, lib.audiocpp_registry_create(None, ctypes.byref(registry)), 'registry')
        _check(lib, lib.audiocpp_model_load(registry, str(path).encode(),
                                            ctypes.byref(_ModelConfig(b'qwen3_tts', None, None, None)),
                                            None, ctypes.byref(model)), 'loading Qwen3-TTS')
        if variant == 'base':
            _check(lib, lib.audiocpp_options_set(options, b'qwen3_tts.voice_prompt_cache_slots',
                                                 str(PROMPT_CACHE_SLOTS).encode()), 'session options')
        _check(lib, lib.audiocpp_session_create(model, b'tts', b'offline',
                                                ctypes.byref(_BackendConfig(b'cpu', 0, threads)),
                                                options, ctypes.byref(session)), 'session')
    except BaseException:
        lib.audiocpp_session_free(session)
        lib.audiocpp_model_free(model)
        lib.audiocpp_registry_free(registry)
        raise
    finally:
        lib.audiocpp_options_free(options)
    return Loaded(lib=lib, registry=registry, model=model, session=session, threads=threads, variant=variant)


def loaded(variant: str, threads: int = 0) -> Loaded:
    """The `variant` model, loaded; the other one, if loaded, is freed first."""
    global _loaded
    threads = threads if threads > 0 else default_threads()
    if _loaded is not None and (_loaded.variant, _loaded.threads) == (variant, threads):
        return _loaded
    if _loaded is not None:
        close(_loaded)
        _loaded = None
    started = time.monotonic()
    _loaded = load(model_path(variant), threads, variant)
    log.info('Qwen3-TTS %s loaded in %.1fs, %d threads', variant, time.monotonic() - started, threads)
    return _loaded


def close(model: Loaded) -> None:
    model.lib.audiocpp_session_free(model.session)
    model.lib.audiocpp_model_free(model.model)
    model.lib.audiocpp_registry_free(model.registry)


def speak(model: Loaded, text: str, *, speaker: str | None = None, reference: Clip | None = None,
          transcript: str | None = None, language: str = '', instruct: str = '',
          seed: int | None = None) -> array.array:
    """float32 mono samples at SAMPLE_RATE: `text` by the CustomVoice `speaker`,
    or cloned from the `reference` clip, with its `transcript` when there is
    one. `language` is audio.cpp's code ('' lets the model tell); `instruct`,
    a style instruction for a CustomVoice speaker."""
    lib = model.lib
    request = lib.audiocpp_request_create()
    result = ctypes.c_void_p()
    try:
        _check(lib, lib.audiocpp_request_set_text(request, text.encode('utf-8'),
                                                  language.encode() if language else None), 'text')
        options = []
        if seed is not None:
            options.append(('seed', str(int(seed) & 0x7FFFFFFF)))
        if reference is not None:
            samples = (ctypes.c_float * len(reference.samples)).from_buffer(reference.samples)
            _check(lib, lib.audiocpp_request_set_voice_audio(request, samples, reference.frames, reference.rate,
                                                             reference.channels), 'reference clip')
            options.append(('reference_text', transcript) if transcript else ('x_vector_only_mode', 'true'))
        elif speaker:
            options.append(('voice_id', speaker))
            if instruct:
                options.append(('instruct', instruct))
        for key, value in options:
            _check(lib, lib.audiocpp_request_set_option(request, key.encode(), value.encode('utf-8')), key)
        _check(lib, lib.audiocpp_session_run(model.session, request, ctypes.byref(result)), 'synthesis')
        data, frames = ctypes.POINTER(ctypes.c_float)(), ctypes.c_size_t()
        rate, channels = ctypes.c_int(), ctypes.c_int()
        _check(lib, lib.audiocpp_result_audio(result, ctypes.byref(data), ctypes.byref(frames),
                                              ctypes.byref(rate), ctypes.byref(channels)), 'synthesis')
        if rate.value != SAMPLE_RATE or channels.value != 1:
            raise EngineError(f'Qwen3-TTS made {channels.value} channel(s) at {rate.value} Hz')
        out = array.array('f')
        out.frombytes(ctypes.string_at(data, frames.value * 4))
        return out
    finally:
        lib.audiocpp_result_free(result)
        lib.audiocpp_request_free(request)


@dataclass
class Speech:
    path: Path
    duration_sec: float
    sample_rate: int
    seconds: float  # wall time


def trim_silence(samples: array.array, rate: int, keep_sec: float = 0.1,
                 below_peak_db: float = 30.0) -> array.array:
    """The samples without the silence before and after the speech.

    A line can open or close with near silence or a breath, and the host places the line at its subtitle's
    start, so the speech would come late. Silence is any 20 ms frame quieter
    than the loudest frame by `below_peak_db`; `keep_sec` of it stays on each
    side, so soft onsets and decaying endings are kept.
    """
    frame = max(1, rate // 50)
    energies = []
    for start in range(0, len(samples), frame):
        chunk = samples[start:start + frame]
        energies.append(sum(x * x for x in chunk) / len(chunk))
    peak = max(energies, default=0.0)
    if peak <= 0.0:
        return samples
    floor = peak * 10.0 ** (-below_peak_db / 10.0)
    loud = [i for i, energy in enumerate(energies) if energy > floor]
    keep = int(keep_sec * rate)
    begin = max(0, loud[0] * frame - keep)
    end = min(len(samples), (loud[-1] + 1) * frame + keep)
    return samples[begin:end]


def write_pcm16(path: Path, samples: array.array, rate: int) -> None:
    pcm = array.array('h', (int(max(-1.0, min(1.0, s)) * 32767.0) for s in samples))
    if sys.byteorder == 'big':
        pcm.byteswap()
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())


def synthesize(text: str, output: Path, *, speaker: str | None = None, reference: Path | None = None,
               transcript: str | None = None, language: str = '', instruct: str = '', seed: int | None = None,
               threads: int = 0, cancel: threading.Event | None = None) -> Speech:
    """Speak `text` into `output` (16-bit mono WAV, 24 kHz), by the CustomVoice
    `speaker`, or cloned from `reference` (and its `transcript`, if any). The
    model it needs must be downloaded."""
    started = time.monotonic()
    clip = reference_samples(reference) if reference is not None else None
    model = loaded('base' if clip is not None else 'customvoice', threads)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    samples = speak(model, text, speaker=speaker, reference=clip, transcript=(transcript or '').strip(),
                    language=language, instruct=instruct, seed=seed)
    if cancel is not None and cancel.is_set():
        raise Cancelled()
    samples = trim_silence(samples, SAMPLE_RATE)
    output.parent.mkdir(parents=True, exist_ok=True)
    part = output.with_name(output.name + '.part')
    write_pcm16(part, samples, SAMPLE_RATE)
    part.replace(output)
    return Speech(output, len(samples) / SAMPLE_RATE, SAMPLE_RATE, time.monotonic() - started)
