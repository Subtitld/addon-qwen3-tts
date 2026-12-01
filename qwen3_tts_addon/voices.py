"""The voices: Qwen3-TTS CustomVoice's nine speakers, and the clone.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The speakers are the CustomVoice model's (QwenLM/Qwen3-TTS's README lists
them); each has a native language but speaks all ten. The clone uses the Base
model with the speaker's clip. The ids are the add-on's since 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass

CLONE = 'qwen3-clone'


@dataclass(frozen=True)
class Voice:
    id: str
    language: str        # native language, BCP-47; '*' for the clone
    display_name: str
    speaker: str         # the CustomVoice speaker id; '' for the clone

    @property
    def variant(self) -> str:
        return 'base' if self.id == CLONE else 'customvoice'


VOICES: tuple[Voice, ...] = (
    Voice('qwen3-vivian', 'zh-cn', 'Vivian — bright young female (Chinese)', 'Vivian'),
    Voice('qwen3-serena', 'zh-cn', 'Serena — warm young female (Chinese)', 'Serena'),
    Voice('qwen3-uncle-fu', 'zh-cn', 'Uncle Fu — mellow seasoned male (Chinese)', 'Uncle_Fu'),
    Voice('qwen3-dylan', 'zh-cn', 'Dylan — youthful male (Chinese, Beijing dialect)', 'Dylan'),
    Voice('qwen3-eric', 'zh-cn', 'Eric — lively male (Chinese, Sichuan dialect)', 'Eric'),
    Voice('qwen3-ryan', 'en', 'Ryan — dynamic male (English)', 'Ryan'),
    Voice('qwen3-aiden', 'en', 'Aiden — sunny American male (English)', 'Aiden'),
    Voice('qwen3-ono-anna', 'ja', 'Ono Anna — playful young female (Japanese)', 'Ono_Anna'),
    Voice('qwen3-sohee', 'ko', 'Sohee — warm young female (Korean)', 'Sohee'),
    Voice(CLONE, '*', 'Custom voice (clone from 3+ second reference)', ''),
)
BY_ID: dict[str, Voice] = {v.id: v for v in VOICES}

# The manifest's languages, and audio.cpp's code for each (the primary tag).
LANGUAGES: tuple[str, ...] = ('zh-cn', 'en', 'ja', 'ko', 'de', 'fr', 'ru', 'pt', 'es', 'it')
CODES = {tag.split('-', 1)[0] for tag in LANGUAGES}


def language_code(raw) -> str:
    """audio.cpp's language for a BCP-47 tag (`pt-BR` -> pt), or '' to let the model tell."""
    primary = str(raw or '').strip().lower().replace('_', '-').split('-', 1)[0]
    return primary if primary in CODES else ''


def manifest_voices() -> list[dict]:
    out = []
    for v in VOICES:
        entry = {'id': v.id, 'language': v.language, 'display_name': v.display_name}
        if v.id == CLONE:
            entry['requires'] = ['voice_ref_audio']
        out.append(entry)
    return out
