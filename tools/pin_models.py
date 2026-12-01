#!/usr/bin/env python3
"""Pin the model files the add-on downloads: qwen3_tts_addon/pins.json.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Qwen3-TTS 1.7B as audio.cpp's GGUFs, from audio-cpp/audio.cpp-gguf at a pinned
revision: CustomVoice (the nine speakers) and Base (cloning), each file's
size and sha256 from the Hugging Face tree at that revision.

    python tools/pin_models.py [--revision SHA]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = 'audio-cpp/audio.cpp-gguf'
REVISION = '260c7cdefe0c7508190235869deae079782dd5e4'
FILES = {
    'customvoice': 'Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf',
    'base': 'Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf',
}
OUT = Path(__file__).resolve().parents[1] / 'qwen3_tts_addon' / 'pins.json'


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--revision', default=REVISION)
    args = parser.parse_args(argv)
    files = {}
    for key, path in FILES.items():
        folder = path.rsplit('/', 1)[0]
        url = f'https://huggingface.co/api/models/{REPO}/tree/{args.revision}/{folder}'
        with urllib.request.urlopen(url, timeout=60) as response:
            tree = {entry['path']: entry for entry in json.loads(response.read())}
        entry = tree.get(path)
        if entry is None or not entry.get('lfs'):
            raise SystemExit(f'{path} is not at {args.revision}')
        files[key] = {'path': path, 'size': entry['size'], 'sha256': entry['lfs']['oid']}
        print(f'{key}: {path}, {entry["size"] / 1e9:.2f} GB')
    OUT.write_text(json.dumps({'repo': REPO, 'revision': args.revision, 'files': files}, indent=1) + '\n',
                   encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
