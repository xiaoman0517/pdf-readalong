"""Global configuration for the read-along server (local-first defaults)."""
from __future__ import annotations

import json
import os
from pathlib import Path

# Resolve everything to local cached weights: never stall on network access.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

READALONG_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = READALONG_DIR.parent

CACHE_DIR = Path(os.environ.get("READALONG_CACHE", str(READALONG_DIR / "cache")))
BOOKS_DIR = CACHE_DIR / "books"
PAGES_DIR = CACHE_DIR / "pages"
AUDIO_DIR = CACHE_DIR / "audio"
EXPLAIN_DIR = CACHE_DIR / "explanations"

for _d in (CACHE_DIR, BOOKS_DIR, PAGES_DIR, AUDIO_DIR, EXPLAIN_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- TTS ----
TTS_MODEL = os.environ.get("READALONG_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
TTS_DEVICE = os.environ.get("READALONG_TTS_DEVICE", "")  # "" -> auto (cuda:0 if available)
# 12 contiguous sentences per batch: synthesis cost is dominated by the
# longest sentence in the batch. 12 amortizes that over ~1.5x as much audio as
# 8 while keeping VRAM low enough to share the GPU with Ollama's qwen3:8b
# explanations (16-sentence batches reserved ~26GB and thrashed on a 24GB card
# once explanations were running alongside).
TTS_BATCH_SIZE = int(os.environ.get("READALONG_TTS_BATCH", "12"))
# Cap the PyTorch allocator so it leaves room for Ollama on the same GPU;
# without a cap the caching allocator can reserve almost the whole card and
# both models slow down badly.
TTS_GPU_FRACTION = float(os.environ.get("READALONG_TTS_GPU_FRACTION", "0.72"))
# Proactive lookahead: before playback starts, wait once for this many upcoming
# sentences to have both audio and LLM explanations cached (= one TTS batch, so
# the whole first batch is ready when playback begins and the worker can start
# the next batch immediately). While reading, keep prefetching explanations for
# EXPLAIN_AHEAD sentences ahead so panels appear immediately instead of waiting
# per sentence. Explanations are voice-independent and stay cached when the
# reader switches voices.
PRIME_SENTENCES = int(os.environ.get("READALONG_PRIME_SENTENCES", "12"))
# If the next TTS batch is predicted to take longer than the cached prime audio
# can cover at 1x playback (dense/long sentences), /prepare expands the prime to
# this many sentences once so continuous playback still has no batch-boundary
# stall. Capped by EXPLAIN_AHEAD so prefetch fills explanations for all of them.
PRIME_MAX_SENTENCES = int(os.environ.get("READALONG_PRIME_MAX_SENTENCES", "24"))
EXPLAIN_AHEAD = int(os.environ.get("READALONG_EXPLAIN_AHEAD", "24"))
EXPLAIN_BATCH = int(os.environ.get("READALONG_EXPLAIN_BATCH", "12"))
DEFAULT_VOICE = os.environ.get("READALONG_DEFAULT_VOICE", "open_en_f_warm")
# Prefer a repo-local reference_voices folder (standalone checkout); fall back
# to the sibling layout when this app lives inside the upstream Qwen3-TTS repo.
_LOCAL_REFS = READALONG_DIR / "reference_voices"
_DEFAULT_REFS = _LOCAL_REFS if _LOCAL_REFS.is_dir() else (REPO_ROOT / "reference_voices")
REFERENCE_DIR = Path(os.environ.get("READALONG_REFS", str(_DEFAULT_REFS)))
AUDIO_EXTS = (".wav", ".wma", ".mp3", ".flac", ".m4a", ".ogg")
# Language tag passed to Qwen3-TTS (this reader targets English books).
TTS_LANGUAGE = "English"

# ---- LLM explanations ----
OLLAMA_URL = os.environ.get("READALONG_OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("READALONG_OLLAMA_MODEL", "qwen3:8b")
OLLAMA_NUM_CTX = int(os.environ.get("READALONG_OLLAMA_NUM_CTX", "4096"))
OLLAMA_KEEP_ALIVE = os.environ.get("READALONG_OLLAMA_KEEP_ALIVE", "30m")

# ---- HTTP ----
HOST = os.environ.get("READALONG_HOST", "127.0.0.1")
PORT = int(os.environ.get("READALONG_PORT", "8765"))
PAGE_RENDER_SCALE = 2.0


def resolve_hf_model(name: str) -> str:
    """Return a local snapshot directory for a HF repo id when available.

    This keeps the app fully offline: HuggingFace cache is inspected directly
    instead of letting transformers do network HEAD checks.
    """
    p = Path(name)
    if p.exists():
        return str(p)

    hub = Path(
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or (Path.home() / ".cache" / "huggingface" / "hub")
    )
    base = hub / ("models--" + name.replace("/", "--"))
    ref_file = base / "refs" / "main"
    if ref_file.exists():
        snap = base / "snapshots" / ref_file.read_text(encoding="utf-8").strip()
        if snap.is_dir():
            return str(snap)
    return name


def list_voices() -> list[dict]:
    """Discover reference voices: an audio file + a same-named .txt transcript."""
    voices: list[dict] = []
    if not REFERENCE_DIR.is_dir():
        return voices
    for f in sorted(REFERENCE_DIR.iterdir()):
        if not f.is_file() or f.suffix.lower() not in AUDIO_EXTS:
            continue
        txt = f.with_suffix(".txt")
        if not txt.exists():
            continue
        stem = f.stem
        label = stem.replace("_", " ")
        if stem.startswith("my_voice") and len(stem) > len("my_voice"):
            label = stem[len("my_voice"):].strip("_") or "default"
            label = "我的声音 · " + label
        meta_path = f.with_suffix(".json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("label"):
                    label = str(meta["label"])
            except Exception:  # noqa: BLE001
                pass
        voices.append({"id": stem, "label": label, "audio": str(f), "text": str(txt)})
    return voices


def get_voice(voice_id: str | None) -> dict:
    voices = list_voices()
    if not voices:
        raise RuntimeError(
            f"未在 {REFERENCE_DIR} 找到参考音色（需要同名音频 + .txt 文本）"
        )
    if voice_id:
        for v in voices:
            if v["id"] == voice_id:
                return v
    for v in voices:
        if v["id"] == DEFAULT_VOICE:
            return v
    return voices[0]
