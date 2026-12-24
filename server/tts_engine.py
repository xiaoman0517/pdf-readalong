"""Qwen3-TTS engine wrapper: lazy local loading + batched voice-clone synthesis."""
from __future__ import annotations

import sys
import threading
import time

from . import config


class TTSEngine:
    def __init__(self) -> None:
        self._model = None
        self._prompts: dict[str, object] = {}
        self._load_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self.state = "idle"
        self.error: str | None = None
        self.device: str | None = None
        self.load_seconds: float | None = None

    def status(self) -> dict:
        return {
            "state": self.state,
            "error": self.error,
            "model": config.TTS_MODEL,
            "device": self.device,
            "load_seconds": self.load_seconds,
            "batch_size": config.TTS_BATCH_SIZE,
        }

    def load(self):
        """Load the model offline from the local HF snapshot (idempotent)."""
        with self._load_lock:
            if self._model is not None:
                return self._model
            self.state = "loading"
            self.error = None
            t0 = time.time()
            try:
                import torch
                from qwen_tts import Qwen3TTSModel

                device = config.TTS_DEVICE or (
                    "cuda:0" if torch.cuda.is_available() else "cpu"
                )
                dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
                if device.startswith("cuda") and config.TTS_GPU_FRACTION > 0:
                    try:
                        idx = int(device.split(":", 1)[1]) if ":" in device else None
                        torch.cuda.set_per_process_memory_fraction(
                            min(1.0, config.TTS_GPU_FRACTION), idx
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[tts] could not set GPU memory fraction: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                model_path = config.resolve_hf_model(config.TTS_MODEL)
                model = Qwen3TTSModel.from_pretrained(
                    model_path,
                    device_map=device,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
                self._model = model
                self.device = device
                # Build the default voice prompt and run one tiny generation so
                # the first real request does not pay one-time encoding/CUDA
                # warmup costs on top of the first batch.
                self._warmup()
                self.load_seconds = round(time.time() - t0, 2)
                self.state = "ready"
                return model
            except Exception as exc:  # noqa: BLE001
                self.state = "error"
                self.error = str(exc)
                raise

    def _warmup(self) -> None:
        """Best-effort: voice prompt encoding + one short dummy synthesis."""
        try:
            voices = config.list_voices()
            if not voices:
                return
            voice = config.get_voice(None)
            prompt = self._get_prompt(voice["id"])
            with self._gpu_lock:
                self._model.generate_voice_clone(
                    text=["Hello."],
                    language=[config.TTS_LANGUAGE],
                    voice_clone_prompt=prompt,
                    non_streaming_mode=True,
                    max_new_tokens=96,
                )
        except Exception:  # noqa: BLE001
            pass

    def _get_prompt(self, voice_id: str):
        if voice_id in self._prompts:
            return self._prompts[voice_id]
        voice = config.get_voice(voice_id)
        with open(voice["text"], "r", encoding="utf-8") as f:
            ref_text = f.read().strip()
        prompt = self._model.create_voice_clone_prompt(
            ref_audio=voice["audio"],
            ref_text=ref_text,
            x_vector_only_mode=False,
        )
        self._prompts[voice_id] = prompt
        return prompt

    @staticmethod
    def _token_cap(text_len: int) -> int:
        """Upper bound for 12Hz codec tokens based on the longest input text.

        Normal narration here uses ~0.6-0.9 tokens per character. The previous
        generous `5 * chars + 96` bound allowed a 9-character sentence to run
        to ~900 tokens (75s audio) if EOS failed, dragging the entire 12-sentence
        batch and its VRAM peak. Keep a safe margin for slow voices/pauses,
        while bounding worst-case runaway output.
        """
        return max(48, min(1200, int(text_len * 1.3) + 48))

    def synth_batch(self, texts: list[str], voice_id: str) -> tuple[list[list[float]], int]:
        """Synthesize several sentences in one batched generate() call."""
        model = self.load()
        with self._gpu_lock:
            prompt = self._get_prompt(voice_id)
            longest = max(len(t) for t in texts)
            max_new_tokens = self._token_cap(longest)
            wavs, sr = model.generate_voice_clone(
                text=texts,
                language=[config.TTS_LANGUAGE] * len(texts),
                voice_clone_prompt=prompt,
                non_streaming_mode=True,
                max_new_tokens=max_new_tokens,
            )
            # Rare EOS failures can still produce an absurdly long waveform for
            # a short sentence. Retry only that sentence with a cap based on its
            # own length so normal batches keep their batching benefit.
            if sr:
                for i, text in enumerate(texts):
                    wav = wavs[i]
                    try:
                        dur = len(wav) / float(sr)
                    except TypeError:
                        continue
                    allowed = max(6.0, len(text) * 0.2)
                    if dur <= allowed:
                        continue
                    retry_cap = max(24, min(max_new_tokens, int(len(text) * 1.1) + 24))
                    print(
                        f"[tts] abnormal output index={i} chars={len(text)} "
                        f"dur={dur:.1f}s batch_cap={max_new_tokens} -> retry alone cap={retry_cap}",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        rwavs, rsr = model.generate_voice_clone(
                            text=[text],
                            language=[config.TTS_LANGUAGE],
                            voice_clone_prompt=prompt,
                            non_streaming_mode=True,
                            max_new_tokens=retry_cap,
                        )
                        if rwavs:
                            wavs[i] = rwavs[0]
                            if rsr:
                                sr = rsr
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[tts] abnormal output retry failed index={i}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
            return wavs, sr
