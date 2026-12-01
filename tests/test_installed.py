"""The frozen binary, unpacked from its release archive the way Subtitld installs it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

$QWEN3_TTS_TEST_BINARY names the binary; without it these tests skip. The
release workflow sets it on every platform. CI proves the bundle with
--self-test (audio.cpp loaded with Qwen3-TTS in it, a clip read) and the
protocol. The tests marked `weights` also speak, clone and cancel for real;
they run when $QWEN3_TTS_TEST_MODELS_DIR holds the models (as
$SUBTITLD_MODELS_DIR would, qwen3-tts/<revision>/... inside), and download
them, 5.5 GB, when it does not:

    QWEN3_TTS_TEST_BINARY=... QWEN3_TTS_TEST_MODELS_DIR=~/.cache/subtitld/models pytest tests/test_installed.py
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import wave
from pathlib import Path

import pytest

BINARY = os.environ.get('QWEN3_TTS_TEST_BINARY', '')
MODELS = os.environ.get('QWEN3_TTS_TEST_MODELS_DIR', '')
pytestmark = pytest.mark.skipif(not BINARY, reason='QWEN3_TTS_TEST_BINARY is not set')
needs_weights = pytest.mark.skipif(not MODELS, reason='QWEN3_TTS_TEST_MODELS_DIR is not set')


class Addon:
    """The binary on the protocol, with a watchdog so a hang fails instead of stalling CI."""

    def __init__(self, tmp_path: Path, timeout: float):
        env = dict(os.environ, SUBTITLD_TEMP_DIR=str(tmp_path),
                   SUBTITLD_MODELS_DIR=MODELS or str(tmp_path / 'models'))
        self.proc = subprocess.Popen([BINARY], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, env=env)
        self.timer = threading.Timer(timeout, self.proc.kill)
        self.timer.start()

    def send(self, frame: dict) -> None:
        self.proc.stdin.write((json.dumps(frame) + '\n').encode())
        self.proc.stdin.flush()

    def read(self) -> dict:
        line = self.proc.stdout.readline()
        assert line, 'the add-on closed its output (crashed or timed out)'
        return json.loads(line)

    def until_terminal(self, req_id: str, on_progress=None) -> dict:
        while True:
            frame = self.read()
            if frame.get('id') != req_id:
                continue
            if frame['type'] in ('result', 'error'):
                return frame
            if on_progress is not None:
                on_progress(frame)

    def close(self) -> int:
        try:
            self.send({'type': 'shutdown'})
        except (BrokenPipeError, OSError):
            pass
        try:
            return self.proc.wait(timeout=15)
        finally:
            self.timer.cancel()
            self.proc.kill()


def test_version():
    out = subprocess.run([BINARY, '--version'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stdout.startswith('qwen3-tts-addon ')


def test_self_test_loads_audiocpp():
    out = subprocess.run([BINARY, '--self-test'], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report['ok'] is True and report['frames'] == 16000 and report['voices'] == 10
    assert 'qwen3_tts' in report['families'] and report['runtime'].startswith('audio.cpp ')


def test_handshake_and_refusals(tmp_path):
    addon = Addon(tmp_path, timeout=120)
    try:
        hello = addon.read()
        assert hello['type'] == 'hello' and hello['addon'] == 'qwen3-tts'
        addon.send({'type': 'ready', 'host': 'test'})
        addon.send({'id': 'a', 'type': 'tts.synthesize',
                    'params': {'text': 'Hi', 'voice': 'nope', 'language': 'en', 'output_path': str(tmp_path / 'a.wav')}})
        assert addon.until_terminal('a')['code'] == 'unsupported_voice'
        addon.send({'id': 'b', 'type': 'tts.synthesize',
                    'params': {'text': 'Hi', 'voice': 'qwen3-clone', 'language': 'en',
                               'output_path': str(tmp_path / 'b.wav')}})
        assert addon.until_terminal('b')['code'] == 'bad_params'
    finally:
        assert addon.close() == 0


def _seconds(path: Path) -> float:
    with wave.open(str(path)) as clip:
        assert clip.getframerate() == 24000 and clip.getnchannels() == 1
        frames = clip.readframes(clip.getnframes())
        seconds = clip.getnframes() / 24000
    assert any(frames[i] for i in range(0, len(frames), 97)), f'{path.name}: the audio is silent'
    return seconds


@pytest.mark.weights
@needs_weights
def test_speaks_three_languages_and_clones(tmp_path):
    addon = Addon(tmp_path, timeout=3600)
    try:
        addon.read()
        lines = [('qwen3-ryan', 'en', 'The door was already open when I got here, so I walked in.'),
                 ('qwen3-ryan', 'pt-BR', 'O tempo está bom hoje, e nós vamos para a praia.'),
                 ('qwen3-vivian', 'zh-CN', '今天天气很好，我们去海边吧。')]
        for index, (voice, language, text) in enumerate(lines):
            out = tmp_path / f'{index}.wav'
            addon.send({'id': str(index), 'type': 'tts.synthesize', 'params': {
                'text': text, 'voice': voice, 'language': language, 'seed': 5, 'output_path': str(out)}})
            result = addon.until_terminal(str(index))
            assert result['type'] == 'result', (voice, result)
            assert 1.0 < _seconds(out) < 12, voice
        reference = tmp_path / '0.wav'   # 24 kHz: passed to audio.cpp as it is
        for req_id, transcript in (('c', lines[0][2]), ('d', '')):
            clone = tmp_path / f'{req_id}.wav'
            addon.send({'id': req_id, 'type': 'tts.synthesize', 'params': {
                'text': 'This is a different sentence in the same voice.', 'voice': 'qwen3-clone',
                'language': 'en', 'seed': 5, 'output_path': str(clone), 'voice_ref_audio': str(reference),
                'voice_ref_text': transcript}})
            result = addon.until_terminal(req_id)
            assert result['type'] == 'result', (req_id, result)
            assert _seconds(clone) > 1.0
    finally:
        assert addon.close() == 0


@pytest.mark.weights
@needs_weights
def test_cancel_drops_a_line(tmp_path):
    addon = Addon(tmp_path, timeout=3600)
    try:
        addon.read()
        cancelled = []

        def on_progress(frame):
            if not cancelled:
                cancelled.append(frame.get('message'))
                addon.send({'type': 'cancel', 'target': 'a'})

        addon.send({'id': 'a', 'type': 'tts.synthesize', 'params': {
            'text': 'This line is cancelled before it is written.', 'voice': 'qwen3-ryan', 'language': 'en',
            'output_path': str(tmp_path / 'a.wav')}})
        error = addon.until_terminal('a', on_progress)
        assert cancelled and error['type'] == 'error' and error['code'] == 'cancelled'
        assert not (tmp_path / 'a.wav').exists()
    finally:
        assert addon.close() == 0
