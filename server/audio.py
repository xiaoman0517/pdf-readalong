"""Batched sentence audio synthesis with on-disk cache and lookahead scheduling."""
from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from . import config
from .tts_engine import TTSEngine


def _text_hash(text: str, voice_id: str) -> str:
    raw = f"{config.TTS_MODEL}|{config.TTS_LANGUAGE}|{voice_id}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:28]


@dataclass
class _Item:
    key: str
    future: Future
    text: str
    path: Path


@dataclass
class _Request:
    key: str
    book_id: str
    index: int
    sentences: list[dict]
    text: str
    path: Path
    voice_id: str
    future: Future


@dataclass
class _Want:
    book_id: str
    sentences: list[dict]
    voice_id: str
    indices: list[int]
    seq: int | None


class AudioManager:
    """Synthesizes contiguous sentence batches on a single GPU worker thread.

    Measured behavior of Qwen3-TTS-12Hz-1.7B-Base: one batched call costs
    roughly 4x the *longest* sentence's audio duration, almost independent of
    batch size up to ~16. With a batch of 8 sentences, a batch containing one
    long sentence and several short ones can generate more slowly than playback
    consumes it ("batches stall between batches"). A batch of 12 contiguous
    sentences amortizes that longest-sentence cost over ~1.5x as much audio as
    8, while staying small enough that the GPU memory cap leaves room for
    Ollama's qwen3:8b explanations on the same card (16-sentence batches plus
    explanations thrashed VRAM and slowed synthesis down badly).

    The worker never waits for playback to reach a batch boundary: the frontend
    posts its lookahead window (current sentence .. current + 3 batches) and the
    worker fills full contiguous batches from the first missing sentence until
    the window is covered. Explicit audio requests are prioritized at the next
    batch boundary, and stale pending requests are cancelled when the window
    moves (seek / voice change).
    """

    def __init__(self, engine: TTSEngine) -> None:
        self.engine = engine
        self.batch_size = max(1, config.TTS_BATCH_SIZE)
        self._cond = threading.Condition()
        self._running: dict[str, Future] = {}
        self._urgent: dict[str, _Request] = {}
        self._want: _Want | None = None
        self._failed: set[str] = set()
        self._worker_thread: threading.Thread | None = None
        # Priority coordination with the LLM explainer:
        # - explanations only start while the TTS worker is caught up/idle
        #   (see `explanation_safe`);
        # - while an explanation is calling Ollama, lookahead prefetch waits so
        #   the two GPU workloads do not overlap, but an explicit audio request
        #   for the sentence being played/searched still jumps ahead of it.
        self._llm_active = 0
        self._idle = False
        # Set by the explain API while a playback-time explanation is waiting.
        # At batch boundaries the worker may yield to it if enough audio is
        # already buffered ahead of the playhead.
        self._explain_waiting: tuple[str, str] | None = None
        # Optional callback returning an upcoming explanation that has audio
        # cached and still needs an LLM call. Letting the worker probe it at
        # batch boundaries avoids racing with the async prefetch loop when a
        # new lookahead window arrives while the worker is idle.
        self._explain_probe = None
        # While a bulk explanation-cache job is running, TTS must not start
        # new batches: the job gets exclusive use of the GPU so two expensive
        # workloads don't slow each other down.
        self._bulk_mode = False
        # Keep one full batch buffered ahead before pausing lookahead for an
        # LLM call (enough to cover the short prefetch explanation session).
        self._yield_buffer = self.batch_size

    # ---- warmup / worker ----
    def warmup(self) -> None:
        """Start the background worker; it loads/warms the model before idling."""
        self._ensure_worker()

    def _ensure_worker(self) -> None:
        with self._cond:
            if self._worker_thread is None:
                self._worker_thread = threading.Thread(
                    target=self._worker, name="tts-worker", daemon=True
                )
                self._worker_thread.start()

    def _worker(self) -> None:
        try:
            self.engine.load()
        except Exception:  # surfaced on requests; engine.load() retries there
            pass
        while True:
            with self._cond:
                while True:
                    # Low-priority lookahead waits for an in-flight explanation
                    # so Ollama does not slow TTS on the shared GPU. Immediate
                    # audio requests still take priority over the explanation.
                    if self._llm_active > 0 and not self._urgent_needed_locked():
                        self._idle = False
                        self._cond.wait()
                        continue
                    if self._bulk_mode:
                        self._idle = True
                        self._cond.notify_all()
                        self._cond.wait()
                        continue
                    # At a batch boundary, yield to a waiting explanation only
                    # when there is already enough cached audio ahead that the
                    # short LLM call cannot starve playback.
                    if (
                        self._llm_active == 0
                        and not self._running
                        and not self._urgent_needed_locked()
                        and self._can_yield_to_explanation_locked()
                    ):
                        self._idle = True
                        self._cond.notify_all()
                        self._cond.wait(timeout=0.25)
                        continue
                    job = self._next_batch_locked()
                    if job is not None:
                        self._idle = False
                        break
                    self._idle = True
                    self._cond.wait()
            items, voice_id = job
            self._run_batch(items, voice_id)

    def _urgent_needed_locked(self) -> bool:
        for key, req in self._urgent.items():
            if key in self._failed:
                continue
            if not req.path.exists():
                return True
        return False

    # ---- TTS / LLM GPU priority ----
    def _contiguous_cached_locked(self) -> int:
        """Number of consecutive cached sentences from the window's start."""
        want = self._want
        if want is None:
            return 0
        count = 0
        for idx in want.indices:
            text = want.sentences[idx]["text"]
            if self.path_for(text, want.voice_id).exists():
                count += 1
            else:
                break
        return count

    def _yield_target_locked(self) -> tuple[str, str] | None:
        if self._explain_waiting is not None:
            return self._explain_waiting
        probe = self._explain_probe
        if probe is not None:
            try:
                return probe()
            except Exception:  # noqa: BLE001
                return None
        return None

    def _can_yield_to_explanation_locked(self) -> bool:
        waiting = self._yield_target_locked()
        if waiting is None:
            return False
        voice_id, text = waiting
        if not self.path_for(text, voice_id).exists():
            return False
        want = self._want
        if want is None:
            return True
        if want.voice_id != voice_id:
            return False
        return self._contiguous_cached_locked() >= self._yield_buffer

    def set_explain_probe(self, probe) -> None:
        with self._cond:
            self._explain_probe = probe
            self._cond.notify_all()

    # ---- bulk explanation exclusive mode ----
    def begin_bulk_mode(self) -> None:
        """Pause all new TTS work while bulk explanations are being cached.

        The currently running batch (if any) cannot be interrupted mid-call;
        it finishes, then the worker idles and only the bulk explanation job
        runs on the GPU. Pending prefetch/urgent audio requests are cancelled.
        """
        with self._cond:
            self._bulk_mode = True
            self._want = None
            for key, req in list(self._urgent.items()):
                if key in self._running:
                    continue
                self._urgent.pop(key, None)
                if not req.future.done():
                    req.future.set_exception(RuntimeError("已暂停语音合成：正在提前缓存解释"))
            self._cond.notify_all()

    def end_bulk_mode(self) -> None:
        with self._cond:
            self._bulk_mode = False
            self._cond.notify_all()

    def clear_book(self, book_id: str) -> None:
        """Drop queued prefetch/urgent audio work for one book (leaving it)."""
        with self._cond:
            if self._want is not None and self._want.book_id == book_id:
                self._want = None
            for key, req in list(self._urgent.items()):
                if req.book_id == book_id and key not in self._running:
                    self._urgent.pop(key, None)
                    if not req.future.done():
                        req.future.set_exception(RuntimeError("已停止该书的语音任务"))
            self._cond.notify_all()

    def clear_other_books(self, keep_book_id: str) -> None:
        """Drop queued audio work for every book except the active one."""
        with self._cond:
            if self._want is not None and self._want.book_id != keep_book_id:
                self._want = None
            for key, req in list(self._urgent.items()):
                if req.book_id != keep_book_id and key not in self._running:
                    self._urgent.pop(key, None)
                    if not req.future.done():
                        req.future.set_exception(RuntimeError("已切换到其他书籍"))
            self._cond.notify_all()

    def note_explanation_waiting(self, voice_id: str, text: str) -> None:
        with self._cond:
            self._explain_waiting = (voice_id, text)
            self._cond.notify_all()

    def clear_explanation_waiting(self) -> None:
        with self._cond:
            self._explain_waiting = None
            self._cond.notify_all()

    def try_begin_explanation(self, voice_id: str, text: str) -> bool:
        """Claim the GPU for Ollama if TTS can safely yield; check+mark atomically.

        True only when the TTS worker is idle (finished or paused at a batch
        boundary with enough buffered audio), no other explanation is active,
        nothing urgent needs synthesis, and the current sentence's audio is
        already cached. The caller must pair a True result with
        `end_explanation()`.
        """
        with self._cond:
            if not (
                self._idle
                and not self._running
                and self._llm_active == 0
                and not self._urgent_needed_locked()
                and self.path_for(text, voice_id).exists()
            ):
                return False
            self._explain_waiting = None
            self._idle = False
            self._llm_active += 1
            self._cond.notify_all()
            return True

    def try_begin_bulk_explanation(self) -> bool:
        """Claim the GPU for one offline bulk-explanation sentence.

        Unlike playback explanations, bulk pre-generation is voice-independent
        and does not require the sentence's audio to be cached. It still only
        starts when the TTS worker is idle (caught up / no pending batch), so
        speech synthesis always has priority. The caller must pair a True
        result with `end_explanation()`.
        """
        with self._cond:
            if not (
                self._idle
                and not self._running
                and self._llm_active == 0
                and self._explain_waiting is None
                and not self._urgent_needed_locked()
            ):
                return False
            self._idle = False
            self._llm_active += 1
            self._cond.notify_all()
            return True

    def reserve_explanation(self) -> None:
        """Reserve the GPU for an immediate explanation without overlapping TTS.

        Stops the worker from starting new prefetch batches; the caller then
        waits for any already-running TTS batch to finish (`tts_batch_busy`)
        before calling Ollama, so the two GPU workloads never contend.
        """
        with self._cond:
            self._idle = False
            self._llm_active += 1
            self._cond.notify_all()

    def tts_batch_busy(self) -> bool:
        with self._cond:
            return bool(self._running)

    def end_explanation(self) -> None:
        with self._cond:
            self._llm_active = max(0, self._llm_active - 1)
            self._cond.notify_all()

    # ---- paths ----
    def path_for(self, text: str, voice_id: str) -> Path:
        return config.AUDIO_DIR / f"{_text_hash(text, voice_id)}.wav"

    # ---- public API ----
    def future_for(
        self, book_id: str, sentences: list[dict], index: int, voice_id: str
    ) -> Future | None:
        """Ensure audio for `index` exists or is being generated.

        Returns a Future if generation was scheduled (or is already in flight),
        or None when the wav is already cached.
        """
        if index < 0 or index >= len(sentences):
            raise IndexError(index)
        text = sentences[index]["text"]
        path = self.path_for(text, voice_id)
        if path.exists():
            return None
        key = _text_hash(text, voice_id)
        self._ensure_worker()
        with self._cond:
            fut = self._running.get(key)
            if fut is not None:
                return fut
            self._failed.discard(key)
            req = self._urgent.get(key)
            if req is None:
                fut = Future()
                req = _Request(
                    key=key,
                    book_id=book_id,
                    index=index,
                    sentences=sentences,
                    text=text,
                    path=path,
                    voice_id=voice_id,
                    future=fut,
                )
                self._urgent[key] = req
                self._cond.notify_all()
            return req.future

    def prefetch(
        self,
        book_id: str,
        sentences: list[dict],
        indices: list[int],
        voice_id: str,
        seq: int | None = None,
    ) -> None:
        """Record the reader's lookahead window and wake the worker.

        The window is the set of sentences near the playhead that should be
        ready soon. The worker always builds full contiguous batches starting at
        the first missing sentence, so it keeps generating ahead of playback
        without waiting for the playhead to cross a batch boundary.
        """
        n = len(sentences)
        idxs = sorted({i for i in indices if 0 <= i < n})
        if not idxs:
            return
        self._ensure_worker()
        with self._cond:
            cur = self._want
            if (
                seq is not None
                and cur is not None
                and cur.book_id == book_id
                and cur.voice_id == voice_id
                and cur.seq is not None
                and seq < cur.seq
            ):
                return  # out-of-order stale window
            self._want = _Want(book_id, sentences, voice_id, idxs, seq)
            self._failed.clear()
            keep = set(idxs)
            for key, req in list(self._urgent.items()):
                if (
                    req.book_id != book_id
                    or req.voice_id != voice_id
                    or req.index not in keep
                ):
                    self._urgent.pop(key, None)
                    if not req.future.done():
                        req.future.set_exception(RuntimeError("语音请求已取消"))
            self._cond.notify_all()

    # ---- scheduling (called with self._cond held) ----
    def _resolve_ready_urgent_locked(self) -> None:
        for key, req in list(self._urgent.items()):
            if req.path.exists():
                self._urgent.pop(key, None)
                if not req.future.done():
                    req.future.set_result(str(req.path))

    def _build_batch_locked(
        self, start: int, sentences: list[dict], voice_id: str
    ) -> list[_Item]:
        """Build up to `batch_size` missing contiguous sentences starting at `start`."""
        items: list[_Item] = []
        n = len(sentences)
        j = start
        while j < n and len(items) < self.batch_size:
            text = sentences[j]["text"]
            path = self.path_for(text, voice_id)
            j += 1
            if path.exists():
                continue
            key = _text_hash(text, voice_id)
            if key in self._running:
                continue
            req = self._urgent.pop(key, None)
            if req is not None:
                fut = req.future
            else:
                fut = Future()
            if fut.done():
                continue
            self._running[key] = fut
            items.append(_Item(key=key, future=fut, text=text, path=path))
        return items

    def _next_batch_locked(self) -> tuple[list[_Item], str] | None:
        self._resolve_ready_urgent_locked()

        # 1. Explicit audio requests jump the queue at the next batch boundary.
        for key, req in list(self._urgent.items()):
            if req.path.exists() or key in self._running:
                self._urgent.pop(key, None)
                continue
            if req.key in self._failed:
                continue
            items = self._build_batch_locked(req.index, req.sentences, req.voice_id)
            if items:
                return items, req.voice_id

        # 2. Otherwise keep filling full contiguous batches across the window.
        # If the frontier sentence failed, wait for a new prefetch/request
        # instead of spinning in a tight GPU retry loop.
        want = self._want
        if want is None:
            return None
        for idx in want.indices:
            text = want.sentences[idx]["text"]
            if self.path_for(text, want.voice_id).exists():
                continue
            if _text_hash(text, want.voice_id) in self._failed:
                return None
            items = self._build_batch_locked(idx, want.sentences, want.voice_id)
            if items:
                return items, want.voice_id
        return None

    # ---- synthesis ----
    def _run_batch(self, items: list[_Item], voice_id: str) -> None:
        texts = [it.text for it in items]
        t0 = time.time()
        try:
            wavs, sr = self.engine.synth_batch(texts, voice_id)
            dt = time.time() - t0
            print(
                f"[tts] batch n={len(items)} max_chars={max(len(t) for t in texts)} synth={dt:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            if len(wavs) != len(items):
                raise RuntimeError(
                    f"TTS batch size mismatch: got {len(wavs)} wavs for {len(items)} texts"
                )
            for it, wav in zip(items, wavs):
                tmp = it.path.with_name(it.path.name + f".{uuid.uuid4().hex[:8]}.tmp")
                try:
                    sf.write(str(tmp), wav, sr, format="WAV", subtype="PCM_16")
                    os.replace(tmp, it.path)
                    if not it.future.done():
                        it.future.set_result(str(it.path))
                except Exception as exc:  # noqa: BLE001
                    try:
                        if tmp.exists():
                            tmp.unlink()
                    except OSError:
                        pass
                    if not it.future.done():
                        it.future.set_exception(exc)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[tts] batch failed n={len(items)} after {time.time() - t0:.1f}s: {exc}",
                file=sys.stderr,
                flush=True,
            )
            for it in items:
                self._failed.add(it.key)
                if not it.future.done():
                    it.future.set_exception(exc)
        finally:
            with self._cond:
                for it in items:
                    self._running.pop(it.key, None)
                self._cond.notify_all()
