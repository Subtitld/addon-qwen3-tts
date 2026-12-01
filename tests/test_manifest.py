"""manifest.json, pins.json and the code agree with each other.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from qwen3_tts_addon import ADDON_ID, __version__, voices  # noqa: E402
from qwen3_tts_addon import __main__ as addon  # noqa: E402
from qwen3_tts_addon.engine import pins  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / 'manifest.json').read_text(encoding='utf-8'))
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_REVISION = re.compile(r'^[0-9a-f]{40}$')


def test_versions_agree():
    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert MANIFEST['version'] == __version__ == pyproject['project']['version']
    assert re.fullmatch(r'\d\d\.\d\d\.\d+', __version__), 'versions are YY.MM.N'
    assert MANIFEST['id'] == ADDON_ID == 'qwen3-tts'
    assert MANIFEST['executable'] == 'bin/qwen3-tts-addon'


def test_manifest_lists_what_the_code_offers():
    assert MANIFEST['languages'] == list(voices.LANGUAGES)
    assert MANIFEST['voices'] == voices.manifest_voices()
    assert MANIFEST['tasks'] == ['tts.synthesize']
    assert MANIFEST['voice_clone'] is True
    assert MANIFEST['compute'] == 'cpu'
    assert 'accelerators' not in MANIFEST
    [clone] = [v for v in MANIFEST['voices'] if v.get('requires')]
    assert clone['id'] == voices.CLONE and clone['language'] == '*'
    assert 'haiku' in MANIFEST['platforms'] and MANIFEST['haiku_packages'] == ['python3.14']


def test_voice_ids_and_speakers():
    # The ids are the add-on's since 1.0: projects keep them.
    assert [v.id for v in voices.VOICES] == ['qwen3-vivian', 'qwen3-serena', 'qwen3-uncle-fu', 'qwen3-dylan',
                                            'qwen3-eric', 'qwen3-ryan', 'qwen3-aiden', 'qwen3-ono-anna',
                                            'qwen3-sohee', 'qwen3-clone']
    assert voices.BY_ID['qwen3-uncle-fu'].speaker == 'Uncle_Fu' and voices.BY_ID['qwen3-clone'].variant == 'base'
    assert voices.language_code('pt-BR') == 'pt' and voices.language_code('zh_Hans') == 'zh'
    assert voices.language_code('sv') == '' and voices.language_code(None) == ''


def test_options_match_the_code():
    fields = {f['key']: f for f in MANIFEST['config_schema']['fields']}
    assert set(fields) == {'threads', 'voice_ref_audio', 'voice_ref_text', 'skip_ref_text'}
    assert set(addon._options()) <= set(fields)
    assert fields['skip_ref_text']['type'] == 'bool'  # read by the host, not the add-on
    assert 'device' not in fields and 'dtype' not in fields  # went with PyTorch


def test_pins_name_the_ggufs_at_one_revision():
    data = pins()
    assert data['repo'] == 'audio-cpp/audio.cpp-gguf'
    assert _REVISION.match(data['revision'])
    assert set(data['files']) == {'customvoice', 'base'}
    by_id = {m['id']: m for m in MANIFEST['models']}
    for key, model_id in (('customvoice', 'qwen3-tts-1_7b-customvoice'), ('base', 'qwen3-tts-1_7b-base')):
        pin = data['files'][key]
        assert pin['path'].endswith('.gguf') and _SHA256.match(pin['sha256']) and pin['size'] > 1e9
        assert by_id[model_id]['revision'] == data['revision']
        assert by_id[model_id]['size_mb'] == round(pin['size'] / 2**20)


def test_the_licence_is_spelled_out():
    licences = REPO_ROOT / 'THIRD_PARTY_LICENSES' / 'models'
    assert 'Apache License 2.0' in (licences / 'README.md').read_text(encoding='utf-8')
    assert 'Apache License' in (licences / 'Apache-2.0.txt').read_text(encoding='utf-8')
