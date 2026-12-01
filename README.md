# Qwen3-TTS add-on for Subtitld

Multilingual neural TTS based on
[QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), Apache-2.0, run on
the CPU by [audio.cpp](https://github.com/0xShug0/audio.cpp), a ggml runtime.
On Linux, macOS, Windows and Haiku. Each model is about 2.8 GB; a line takes
about half its length to make on a laptop CPU (i7-13700T), with about 3.5 GB
of memory.

Two flavors selected by voice id:

- **9 fixed timbres** — `qwen3-vivian`, `qwen3-serena`, `qwen3-uncle-fu`,
  `qwen3-dylan`, `qwen3-eric` (Chinese); `qwen3-ryan`, `qwen3-aiden`
  (English); `qwen3-ono-anna` (Japanese); `qwen3-sohee` (Korean). Powered
  by Qwen3-TTS-12Hz-1.7B CustomVoice. Each speaker can read any
  of the 10 supported languages, but native language is recommended.
- **Voice clone** — `qwen3-clone` switches to Qwen3-TTS-12Hz-1.7B Base and
  clones from a 3+ second reference clip. With the matching transcript (`voice_ref_text` param) the
  quality jumps noticeably; without it we fall back to x-vector-only
  mode.

The add-on keeps one model loaded and swaps when a line needs the other.

## Languages

10 supported: Chinese, English, Japanese, Korean, German, French, Russian,
Portuguese, Spanish, Italian.

## How it runs

audio.cpp runs Qwen3-TTS natively (the talker, the code predictor, the
speech tokenizer and decoder, the speaker encoder), loaded once through its C
API; `tools/build_native.py` builds it with only Qwen3-TTS in. Up to 1.0.6
the add-on ran the `qwen-tts` package on PyTorch; the voices, languages and
settings are the same, except the device and precision settings, which went
with PyTorch. A cancel stops a line before or after it is spoken, not halfway.

## Building

```bash
pip install -e '.[build,dev]'
python tools/build_native.py     # audio.cpp; Linux releases: tools/build_linux.sh
pytest                           # QWEN3_TTS_TEST_MODEL / QWEN3_TTS_TEST_BASE_MODEL for the model tests
pyinstaller pyinstaller.spec --noconfirm
dist/qwen3-tts-addon/qwen3-tts-addon --self-test
```

The release workflow builds and tests the Linux (in an AlmaLinux 8
container, for glibc 2.28), macOS and Windows archives on a `v*` tag; the
Haiku archive is built on Haiku (`tools/build_haiku.py`).

## Model storage

Weights are *not* bundled: they are audio.cpp's GGUFs of the checkpoints, in
8-bit, downloaded from [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)
at a pinned revision, checked by sha256, into Subtitld's model cache
(`qwen3-tts/`). CustomVoice (2.8 GB) is fetched the first time a built-in
speaker is used; Base (2.7 GB) on the first cloned line. The PyTorch weights
earlier versions downloaded into the Hugging Face cache are not used any
more.

## Voice cloning

The `qwen3-clone` voice id treats the per-request `voice_ref_audio`
parameter as the reference (a WAV file; other formats need ffmpeg). Without an explicit
reference, the add-on falls back to the addon-config-level
`voice_ref_audio` (a default reference clip the user picks once).

If you also pass `voice_ref_text` (or set it in the addon config), the
model uses ICL mode for higher fidelity. Otherwise it uses
x-vector-only mode (no transcript needed, slightly lower quality).

## License

The wrapper code in this repo is Apache-2.0. The Qwen3-TTS model weights
are Apache-2.0 as well — commercial use is permitted (unlike the
Coqui XTTS-v2 weights, which are non-commercial under CPML).
