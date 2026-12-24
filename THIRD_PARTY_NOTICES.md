# Third-Party Notices

This project (`pdf-readalong`) is an unofficial application built on top of
open-source software and models. It is not affiliated with or endorsed by the
Qwen team, Alibaba, Artifex, or any reference-voice contributor.

## Runtime dependencies

- **Qwen3-TTS** — https://github.com/QwenLM/Qwen3-TTS — Apache License 2.0.
  Install `qwen-tts` separately from the upstream repository.
- **Qwen3-TTS model weights** (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`) — downloaded
  separately from Hugging Face; governed by the model card/license published
  for that model. Model weights are not bundled in this repository.
- **PyMuPDF (`pymupdf`)** — dual licensed under GNU AGPL v3.0 or an Artifex
  commercial license. Because this project uses PyMuPDF, the project is
  distributed under AGPL-3.0. For commercial licensing without AGPL
  obligations, obtain a PyMuPDF commercial license or replace PyMuPDF with a
  permissively licensed PDF library.
- **Ollama** — https://github.com/ollama/ollama — MIT License. The default
  explanation model (`qwen3:8b`) is pulled by the user separately and governed
  by its own model license.
- **FastAPI**, **Uvicorn**, **Pydantic**, **httpx**, **SoundFile**, **NumPy**,
  **PyTorch**, **librosa**, **python-multipart** — each under its own
  permissive open-source license.

## Reference voices

The files in `reference_voices/open_en_*` come from the open dataset
[`RPGForgeAI/librivox-character-voices`](https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices)
and are used only as reference audio for text-to-speech voice cloning:

- **CC0 1.0** (LibriVox dramatic readings): `open_en_f_brit`,
  `open_en_f_warm`, `open_en_m_scholar`, `open_en_m_warm`.
- **CC BY 4.0** (VCTK corpus; attribution required): `open_en_f_vctk`,
  `open_en_m_vctk`. See `reference_voices/OPEN_VOICES.md` for source details.

Do not use these voices to impersonate real people. Private or personal voice
samples are intentionally not included in this repository.

## License

The project's own source code is licensed under the GNU Affero General Public
License v3.0 (AGPL-3.0-only). See `LICENSE` for the full license text.
