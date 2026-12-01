# The models

The add-on downloads the models when a line first needs them; none of them is
in this archive. They are Alibaba's Qwen3-TTS-12Hz 1.7B checkpoints,
[Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
and [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base),
with the [Qwen3-TTS 12 Hz speech tokenizer](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz),
released under the Apache License 2.0 ([Apache-2.0.txt](Apache-2.0.txt)), as
converted to GGUF, with their weights in 8-bit, by the audio.cpp project and
published in [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf),
which lists them under the same licence. They are fetched at the revision
`qwen3_tts_addon/pins.json` names and checked against its sha256.

| File | What it is | When it downloads |
|------|------------|-------------------|
| `Qwen3-TTS-12Hz-1.7B-CustomVoice-GGUF/qwen3-tts-12hz-1.7b-customvoice-q8_0.gguf` (2.8 GB) | The CustomVoice model, with its nine speakers, and the speech tokenizer and decoder | The first line by a built-in speaker |
| `Qwen3-TTS-12Hz-1.7B-Base-GGUF/qwen3-tts-12hz-1.7b-base-q8_0_v2.gguf` (2.7 GB) | The Base model, which clones, with the speaker encoder, tokenizer and decoder | The first cloned line |

A cloned voice is made on your computer from the clip Subtitld cuts from the
video. Clone only voices you have the right to use.
