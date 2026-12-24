"""FastAPI server for the local-first PDF read-along app."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import sys
import time
import uuid
import wave
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

import pymupdf as fitz
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .audio import AudioManager
from .explainer import Explainer, ExplainError
from .pdf_parse import parse_pdf
from .tts_engine import TTSEngine

engine = TTSEngine()
audio_manager = AudioManager(engine)
explainer = Explainer()
# One explanation generation at a time, and only when TTS can yield.
explain_lock = asyncio.Lock()
# Per-book ordering for playback-time explanation requests. The frontend sends
# a monotonically increasing `seq` (based on Date.now()) with each request and
# cancels superseded ones; stale requests exit immediately instead of
# generating explanations for sentences the reader has already left.
_explain_latest: dict[str, int] = {}
_explain_cancelled: dict[str, int] = {}
# Latest explanation lookahead target (updated by /api/tts/prefetch) and the
# background worker that fills its explanation cache at GPU-safe boundaries.
_warm_target: dict | None = None
_warm_event = asyncio.Event()
# Optional background bulk explanation generation per book (settings ->
# pre-download explanations for the whole book). Jobs are resumable because
# each generated sentence is written to the on-disk cache immediately.
_bulk_jobs: dict[str, dict] = {}


def _any_bulk_active() -> bool:
    for job in list(_bulk_jobs.values()):
        if job.get("finished"):
            continue
        task = job.get("task")
        if task is not None and not task.done():
            return True
    return False


def _cancel_bulk_jobs(except_book_id: str | None = None) -> None:
    for bid, job in list(_bulk_jobs.items()):
        if except_book_id is not None and bid == except_book_id:
            continue
        task = job.get("task")
        if task is not None and not task.done() and not job.get("finished"):
            job["cancel"] = True


WEB_DIR = config.READALONG_DIR / "web"
_ID_RE = re.compile(r"^[a-f0-9]{16}$")


def _probe_explain_turn():
    """Return the nearest upcoming explanation that has cached audio.

    Used by the TTS worker at batch boundaries so it yields to the LLM even
    before the async prefetch loop has registered its wait.
    """
    target = _warm_target
    if target is None or not target.get("indices"):
        return None
    pick = _next_missing_warm(target)
    if pick is None:
        return None
    _, sent = pick
    voice_id = target["voice_id"]
    if not audio_manager.path_for(sent["text"], voice_id).exists():
        return None
    return voice_id, sent["text"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up both local models in the background so the first sentence is fast.
    audio_manager.set_explain_probe(_probe_explain_turn)
    audio_manager.warmup()
    warm_task = asyncio.create_task(explainer.warmup())
    prefetch_task = asyncio.create_task(_explain_prefetch_loop())
    yield
    audio_manager.set_explain_probe(None)
    prefetch_task.cancel()
    warm_task.cancel()
    for job in list(_bulk_jobs.values()):
        job["cancel"] = True
        task = job.get("task")
        if task is not None and not task.done():
            task.cancel()


app = FastAPI(title="PDF 伴读", lifespan=lifespan)


@app.middleware("http")
async def _no_cache_frontend(request, call_next):
    """Always revalidate the no-build frontend files (ETag -> 304 when unchanged)."""
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/static/") or path == "/":
        response.headers["Cache-Control"] = "no-cache"
    return response


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _book_dir(book_id: str) -> Path:
    if not _ID_RE.match(book_id or ""):
        raise HTTPException(status_code=404, detail="书籍不存在")
    return config.BOOKS_DIR / book_id


@lru_cache(maxsize=16)
def _load_meta_cached(book_id: str) -> str:
    d = _book_dir(book_id)
    meta_path = d / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(book_id)
    return meta_path.read_text(encoding="utf-8")


def _decode_mime(value: str) -> str:
    """Decode RFC 2047 encoded-words that some clients send as filenames."""
    value = str(value or "").strip()
    if not value or "=?" not in value:
        return value
    try:
        from email.header import decode_header, make_header

        return str(make_header(decode_header(value))).strip()
    except Exception:  # noqa: BLE001
        return value


def _clean_book_meta(meta: dict) -> dict:
    meta["filename"] = _decode_mime(meta.get("filename") or "")
    title = _decode_mime(meta.get("title") or "")
    if title.lower().endswith(".pdf"):
        title = title[:-4].rstrip()
    if not title:
        title = Path(meta["filename"]).stem if meta["filename"] else "未命名文档"
    meta["title"] = title
    return meta


def get_meta(book_id: str) -> dict:
    try:
        return _clean_book_meta(json.loads(_load_meta_cached(book_id)))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="书籍不存在")


def _validate_voice(voice: Optional[str]) -> dict:
    try:
        return config.get_voice(voice)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------
# Status & voices
# --------------------------------------------------------------------------

@app.get("/api/status")
async def api_status():
    voices = config.list_voices()
    ollama = await explainer.check_status()
    return {
        "tts": engine.status(),
        "ollama": ollama,
        "voices": voices,
        "default_voice": config.get_voice(None)["id"] if voices else None,
        "batch_size": audio_manager.batch_size,
        "prime_sentences": config.PRIME_SENTENCES,
        "explain_ahead": config.EXPLAIN_AHEAD,
    }


# --------------------------------------------------------------------------
# Books
# --------------------------------------------------------------------------

@app.get("/api/books")
def api_list_books():
    items = []
    if config.BOOKS_DIR.is_dir():
        for d in config.BOOKS_DIR.iterdir():
            mp = d / "meta.json"
            if not d.is_dir() or not mp.exists():
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            m = _clean_book_meta(m)
            items.append({
                "id": m.get("id", d.name),
                "title": m.get("title", ""),
                "filename": m.get("filename", ""),
                "page_count": m.get("page_count", 0),
                "sentence_count": m.get("sentence_count", 0),
                "created_at": m.get("created_at", 0),
            })
    items.sort(key=lambda x: x.get("created_at", 0), reverse=True)
    return {"books": items}


@app.post("/api/books")
async def api_upload_book(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="文件为空")
    if len(data) > 400 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF 文件过大（上限 400MB）")
    if not data[:1024].lstrip().startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="不是有效的 PDF 文件")

    book_id = hashlib.sha256(data).hexdigest()[:16]
    d = _book_dir(book_id)
    meta_path = d / "meta.json"
    if meta_path.exists():
        _load_meta_cached.cache_clear()
        return get_meta(book_id)

    d.mkdir(parents=True, exist_ok=True)
    pdf_path = d / "source.pdf"
    tmp = d / f"source.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_bytes(data)
    tmp.replace(pdf_path)
    filename = Path(_decode_mime(file.filename or "document.pdf")).name
    try:
        parsed = await asyncio.to_thread(parse_pdf, str(pdf_path))
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"PDF 解析失败：{exc}")
    if not parsed.get("sentences"):
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(
            status_code=422,
            detail="未能从该 PDF 中提取到可朗读的英文文本（可能是扫描件或纯图片 PDF）",
        )
    title = str(parsed.pop("title", "") or "").strip() or Path(filename).stem
    meta = {
        "id": book_id,
        "title": title,
        "filename": filename,
        "created_at": time.time(),
        **parsed,
    }
    _write_json_atomic(meta_path, meta)
    _load_meta_cached.cache_clear()
    return meta


@app.post("/api/books/{book_id}/stop")
async def api_stop_book(book_id: str):
    """Stop background explanation/audio work for a book (leaving to home)."""
    global _warm_target
    get_meta(book_id)
    _cancel_bulk_jobs()
    job = _bulk_jobs.get(book_id)
    if job and job.get("task") is not None and not job["task"].done():
        job["cancel"] = True
    audio_manager.clear_book(book_id)
    if _warm_target is not None and _warm_target.get("book_id") == book_id:
        _warm_target = None
    return {"ok": True}


@app.get("/api/books/{book_id}")
async def api_get_book(book_id: str):
    global _warm_target
    meta = get_meta(book_id)
    # Opening a book stops background explanation jobs for any other book and
    # drops queued TTS work that belongs elsewhere.
    _cancel_bulk_jobs(except_book_id=book_id)
    audio_manager.clear_other_books(book_id)
    if _warm_target is not None and _warm_target.get("book_id") != book_id:
        _warm_target = None
    return meta


@app.delete("/api/books/{book_id}")
def api_delete_book(book_id: str):
    d = _book_dir(book_id)
    if not d.exists():
        raise HTTPException(status_code=404, detail="书籍不存在")
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(config.PAGES_DIR / book_id, ignore_errors=True)
    _load_meta_cached.cache_clear()
    return {"ok": True}


@app.get("/api/books/{book_id}/pages/{page}.png")
def api_page_image(book_id: str, page: int):
    meta = get_meta(book_id)
    if page < 0 or page >= int(meta.get("page_count", 0)):
        raise HTTPException(status_code=404, detail="页码超出范围")
    cache_dir = config.PAGES_DIR / book_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{page}.png"
    if not cache.exists():
        src = _book_dir(book_id) / "source.pdf"
        scale = config.PAGE_RENDER_SCALE
        with fitz.open(str(src)) as doc:
            if page >= doc.page_count:
                raise HTTPException(status_code=404, detail="页码超出范围")
            pix = doc[page].get_pixmap(
                matrix=fitz.Matrix(scale, scale), alpha=False
            )
            tmp = cache_dir / f".{page}.{uuid.uuid4().hex[:8]}.tmp.png"
            pix.save(str(tmp))
            tmp.replace(cache)
    return FileResponse(
        cache,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


# --------------------------------------------------------------------------
# TTS
# --------------------------------------------------------------------------

@app.get("/api/books/{book_id}/audio/{index}")
async def api_sentence_audio(
    book_id: str,
    index: int,
    voice: Optional[str] = Query(default=None),
):
    meta = get_meta(book_id)
    sentences = meta["sentences"]
    if index < 0 or index >= len(sentences):
        raise HTTPException(status_code=404, detail="句子索引超出范围")
    voice_obj = _validate_voice(voice)
    fut = audio_manager.future_for(book_id, sentences, index, voice_obj["id"])
    if fut is not None:
        try:
            await asyncio.wrap_future(fut)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"语音合成失败：{exc}")
    path = audio_manager.path_for(sentences[index]["text"], voice_obj["id"])
    if not path.exists():
        raise HTTPException(status_code=500, detail="音频生成失败")
    return FileResponse(
        path,
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


class PrefetchBody(BaseModel):
    book_id: str
    voice: Optional[str] = None
    indices: list[int] = Field(default_factory=list)
    seq: Optional[int] = None
    grammar: bool = True
    explain: bool = True


def _next_missing_warm(target: dict):
    """First lookahead sentence whose explanation is not cached yet.

    Audio is not required: the prefetch loop marks this explanation as waiting
    while TTS finishes synthesizing its sentence, and the worker yields as soon
    as enough audio is buffered (or synthesizes the missing audio first).
    """
    sentences = target["sentences"]
    grammar = target["grammar"]
    for idx in target["indices"]:
        text = sentences[idx]["text"]
        if not explainer.is_cached(text, grammar):
            return idx, sentences[idx]
    return None


def _same_warm_pick(
    target: dict | None, idx: int, text: str, grammar: bool, voice_id: str
) -> bool:
    if target is None or not target.get("indices"):
        return False
    if target.get("voice_id") != voice_id:
        return False
    pick = _next_missing_warm(target)
    if pick is None:
        return False
    return (
        pick[0] == idx
        and pick[1]["text"] == text
        and bool(target["grammar"]) == bool(grammar)
    )


async def _explain_prefetch_loop() -> None:
    """Fill upcoming explanations ahead of playback, yielding GPU to TTS.

    Continuously caches explanations for the nearest upcoming sentences that
    lack one. A missing explanation is claimed by marking it as waiting even
    before its audio exists; the TTS worker keeps synthesizing until the audio
    is buffered far enough ahead and then yields at a batch boundary. While an
    explanation turn is active, TTS prefetch waits (urgent audio can still
    preempt), so Ollama and TTS never contend for VRAM.
    """
    while True:
        try:
            if _any_bulk_active():
                # Bulk explanation caching gets exclusive LLM/GPU access.
                await asyncio.sleep(0.25)
                continue
            target = _warm_target
            if target is None or not target.get("indices"):
                _warm_event.clear()
                await _warm_event.wait()
                continue
            if _next_missing_warm(target) is None:
                _warm_event.clear()
                await _warm_event.wait()
                continue

            async with explain_lock:
                target = _warm_target
                if target is None or not target.get("indices"):
                    continue
                pick = _next_missing_warm(target)
                if pick is None:
                    continue
                idx, sentence = pick
                text = sentence["text"]
                voice_id = target["voice_id"]
                grammar = bool(target["grammar"])
                audio_manager.note_explanation_waiting(voice_id, text)
                got = False
                try:
                    while True:
                        t = _warm_target
                        if not _same_warm_pick(t, idx, text, grammar, voice_id):
                            break
                        if audio_manager.try_begin_explanation(voice_id, text):
                            got = True
                            break
                        await asyncio.sleep(0.08)
                finally:
                    audio_manager.clear_explanation_waiting()
                if not got:
                    continue
                failed = False
                try:
                    done = 0
                    while done < config.EXPLAIN_BATCH:
                        if _any_bulk_active():
                            break
                        t = _warm_target
                        if t is None or not t.get("indices"):
                            break
                        p = _next_missing_warm(t)
                        if p is None:
                            break
                        j, sent = p
                        # Only spend an explanation turn on sentences whose
                        # audio for the current voice already exists. If audio
                        # is missing (new voice / seek to a fresh region), end
                        # the turn so TTS can run; prefetch re-claims the
                        # explanation once the batch is buffered.
                        if not audio_manager.path_for(
                            sent["text"], t["voice_id"]
                        ).exists():
                            break
                        jtext = sent["text"]
                        jprev = t["sentences"][j - 1]["text"] if j > 0 else None
                        try:
                            await explainer.explain(
                                jtext,
                                jprev,
                                include_grammar=t["grammar"],
                                book_id=t["book_id"],
                                index=j,
                            )
                        except ExplainError as exc:
                            failed = True
                            print(
                                f"[explain] prefetch failed index={j}: {exc}",
                                file=sys.stderr,
                                flush=True,
                            )
                            break
                        done += 1
                    if done:
                        print(
                            f"[explain] prefetch batch n={done}",
                            file=sys.stderr,
                            flush=True,
                        )
                finally:
                    audio_manager.end_explanation()
                if failed:
                    await asyncio.sleep(1.0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[explain] prefetch loop error: {exc}", file=sys.stderr, flush=True)
            await asyncio.sleep(1.0)


def _wav_seconds(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            return w.getnframes() / rate if rate else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def _est_audio_seconds(sentence: dict, path: Path) -> float:
    if path.exists():
        dur = _wav_seconds(path)
        if dur > 0:
            return dur
    # English narration here runs ~16 characters/second.
    return max(0.8, len(sentence["text"]) / 15.8)


def _prime_target(
    sentences: list[dict],
    index: int,
    min_count: int,
    max_count: int,
    voice_id: str,
    explain: bool,
) -> int:
    """Choose how many sentences to prime so the next TTS batch fits in the buffer.

    Priming is always at least `min_count` sentences. If the audio duration of
    those sentences is shorter than the predicted time needed to synthesize and
    explain the next contiguous TTS batch, extend the prime (in whole batches)
    up to `max_count`. That turns a likely mid-reading batch stall into part of
    the single upfront wait.
    """
    available = min(max_count, len(sentences) - index)
    target = max(1, min(min_count, available))
    batch = max(1, config.TTS_BATCH_SIZE)
    while target < available:
        buffer = 0.0
        for i in range(index, index + target):
            text = sentences[i]["text"]
            buffer += _est_audio_seconds(
                sentences[i], audio_manager.path_for(text, voice_id)
            )
        next_start = index + target
        nxt = sentences[next_start : next_start + batch]
        if not nxt:
            break
        max_chars = max(len(s["text"]) for s in nxt)
        # Observed: synthesis ~= 0.24s per longest-sentence character, every
        # explanation ~= 1.5-2s. Add a small safety margin.
        work = 0.25 * max_chars + 8.0
        if explain:
            work += 2.2 * len(nxt)
        if buffer >= work:
            break
        target = min(target + batch, available)
    return target


class BulkExplainBody(BaseModel):
    grammar: bool = True
    start: int = 0
    count: Optional[int] = None


def _bulk_cached_count(sentences: list[dict], grammar: bool) -> int:
    return explainer.count_cached([s["text"] for s in sentences], grammar)


def _bulk_status(book_id: str, grammar: bool, meta: dict | None = None) -> dict:
    if meta is None:
        meta = get_meta(book_id)
    sentences = meta["sentences"]
    total = len(sentences)
    cached = _bulk_cached_count(sentences, grammar)
    job = _bulk_jobs.get(book_id)
    task = job.get("task") if job else None
    active = bool(task is not None and not task.done() and not job.get("finished"))
    same = bool(job is not None and bool(job["grammar"]) == bool(grammar))
    return {
        "total": total,
        "cached": cached,
        "missing": max(0, total - cached),
        "done": total > 0 and cached >= total,
        "active": active,
        "cancelling": bool(active and same and job.get("cancel")),
        "grammar": bool(grammar),
        "job_grammar": bool(job["grammar"]) if active and job else None,
        "processed": int(job.get("processed", 0)) if same and job else 0,
        "failed": int(job.get("failed", 0)) if same and job else 0,
        "current": job.get("current") if active and same and job else None,
        "waiting": job.get("waiting") if active and same and job else None,
        "error": job.get("error") if same and job else None,
        "unloaded": bool(job.get("unloaded")) if same and job else False,
    }


async def _bulk_explain_worker(
    book_id: str, sentences: list[dict], job: dict
) -> None:
    """Generate missing explanations in the background, one LLM call at a time.

    While a bulk job is active TTS synthesis is paused server-side, so the GPU
    only runs one expensive workload. A TTS batch that was already in flight
    when the job started finishes first, then the bulk loop runs exclusively.
    Progress is persisted sentence by sentence in the on-disk cache, so
    stopping/restarting or a server restart never loses completed work.
    """
    grammar = job["grammar"]
    limit = job["limit"]
    try:
        while not job["cancel"]:
            idx = job["cursor"]
            while idx < limit:
                if job["cancel"]:
                    return
                if not explainer.is_cached(sentences[idx]["text"], grammar):
                    break
                idx += 1
            job["cursor"] = idx
            if idx >= limit:
                break
            text = sentences[idx]["text"]

            if explain_lock.locked():
                job["waiting"] = "busy"
                await asyncio.sleep(0.08)
                continue

            await explain_lock.acquire()
            turn = False
            try:
                if job["cancel"]:
                    return
                if explainer.is_cached(text, grammar):
                    continue
                if not audio_manager.try_begin_bulk_explanation():
                    # The previously started TTS batch is still running (or
                    # the worker hasn't finished loading); wait until it ends.
                    job["waiting"] = "tts"
                    await asyncio.sleep(0.15)
                    continue
                turn = True
                job["waiting"] = None
                job["current"] = idx
                prev_text = sentences[idx - 1]["text"] if idx > 0 else None
                try:
                    await explainer.explain(
                        text,
                        prev_text,
                        include_grammar=grammar,
                        book_id=book_id,
                        index=idx,
                    )
                except ExplainError as exc:
                    job["failed"] += 1
                    job["consecutive_failures"] += 1
                    job["last_error"] = str(exc)
                    job["cursor"] = idx + 1
                    print(
                        f"[explain] bulk failed index={idx} grammar={grammar}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if job["consecutive_failures"] >= 3:
                        job["error"] = f"连续生成失败：{exc}"
                        return
                    await asyncio.sleep(0.6)
                else:
                    job["processed"] += 1
                    job["consecutive_failures"] = 0
                    job["last_error"] = None
                    job["cursor"] = idx + 1
                    if job["processed"] == 1 or job["processed"] % 20 == 0:
                        print(
                            f"[explain] bulk progress processed={job['processed']} "
                            f"index={idx} grammar={grammar}",
                            file=sys.stderr,
                            flush=True,
                        )
            finally:
                job["current"] = None
                if turn:
                    audio_manager.end_explanation()
                explain_lock.release()
        if (
            not job["cancel"]
            and job["failed"] == 0
            and limit >= len(sentences)
            and _bulk_cached_count(sentences, grammar) >= len(sentences)
        ):
            # Full book is now cached for this grammar mode; release the LLM's
            # VRAM so reading + TTS use the GPU without the model resident.
            await explainer.unload()
            job["unloaded"] = True
            print(
                f"[explain] bulk complete all sentences cached; model unloaded "
                f"grammar={grammar}",
                file=sys.stderr,
                flush=True,
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        job["error"] = str(exc)
        print(f"[explain] bulk loop error: {exc}", file=sys.stderr, flush=True)
    finally:
        job["current"] = None
        job["waiting"] = None
        job["finished"] = True
        job["finished_at"] = time.time()
        if not _any_bulk_active():
            audio_manager.end_bulk_mode()
        if job["processed"]:
            print(
                f"[explain] bulk stopped processed={job['processed']} failed={job['failed']} "
                f"grammar={grammar}",
                file=sys.stderr,
                flush=True,
            )


@app.get("/api/books/{book_id}/explanations/bulk")
async def api_bulk_explain_status(
    book_id: str,
    grammar: bool = Query(default=True),
):
    meta = get_meta(book_id)
    return _bulk_status(book_id, grammar, meta)


@app.post("/api/books/{book_id}/explanations/bulk")
async def api_bulk_explain_start(book_id: str, body: BulkExplainBody):
    global _warm_target
    meta = get_meta(book_id)
    sentences = meta["sentences"]
    n = len(sentences)
    old = _bulk_jobs.get(book_id)
    if old and old.get("task") is not None and not old["task"].done() and not old.get("finished"):
        if bool(old["grammar"]) == bool(body.grammar) and not old.get("cancel"):
            # Same book + same grammar already running: idempotent start.
            return _bulk_status(book_id, body.grammar, meta)
    # Only one bulk explanation job may run at a time; leaving/opening another
    # book cancels old jobs, and starting a new job also stops any previous one.
    _cancel_bulk_jobs()
    start = max(0, min(body.start, n))
    if body.count is None:
        limit = n
    else:
        limit = max(start, min(n, start + body.count))
    job = {
        "grammar": bool(body.grammar),
        "start": start,
        "limit": limit,
        "cursor": start,
        "processed": 0,
        "failed": 0,
        "consecutive_failures": 0,
        "last_error": None,
        "error": None,
        "current": None,
        "waiting": None,
        "cancel": False,
        "finished": False,
        "started_at": time.time(),
        "finished_at": None,
        "task": None,
    }
    # Pause TTS synthesis and live lookahead explanations so bulk caching runs
    # alone on the GPU. A TTS batch already in flight finishes first.
    audio_manager.begin_bulk_mode()
    _warm_target = None
    task = asyncio.create_task(_bulk_explain_worker(book_id, sentences, job))
    job["task"] = task
    _bulk_jobs[book_id] = job
    return _bulk_status(book_id, body.grammar, meta)


@app.post("/api/books/{book_id}/explanations/bulk/cancel")
async def api_bulk_explain_cancel(book_id: str):
    get_meta(book_id)
    job = _bulk_jobs.get(book_id)
    if job and job.get("task") is not None and not job["task"].done():
        job["cancel"] = True
    return {"ok": True}


@app.get("/api/books/{book_id}/prepare")
def api_prepare(
    book_id: str,
    index: int = Query(default=0),
    count: Optional[int] = Query(default=None),
    voice: Optional[str] = Query(default=None),
    grammar: bool = Query(default=True),
    explain: bool = Query(default=True),
    adaptive: bool = Query(default=False),
):
    """Report whether the initial prime window has audio + explanations ready."""
    meta = get_meta(book_id)
    sentences = meta["sentences"]
    n = len(sentences)
    if index >= n:
        return {"count": 0, "audio_ready": 0, "explain_ready": 0, "ready": True}
    index = max(0, index)
    cnt = config.PRIME_SENTENCES if count is None else max(1, min(count, 32))
    cnt = min(cnt, n - index)
    voice_obj = _validate_voice(voice)
    if adaptive:
        cap = max(cnt, min(config.PRIME_MAX_SENTENCES, max(config.EXPLAIN_AHEAD, cnt)))
        cnt = _prime_target(
            sentences, index, cnt, min(n - index, cap), voice_obj["id"], explain
        )
    audio_ready = 0
    for i in range(index, index + cnt):
        if audio_manager.path_for(sentences[i]["text"], voice_obj["id"]).exists():
            audio_ready += 1
        else:
            break
    explain_ready = 0
    if explain:
        for i in range(index, index + cnt):
            if explainer.is_cached(sentences[i]["text"], grammar):
                explain_ready += 1
            else:
                break
    else:
        explain_ready = cnt
    return {
        "count": cnt,
        "audio_ready": audio_ready,
        "explain_ready": explain_ready,
        "tts_busy": audio_manager.tts_batch_busy(),
        "ready": audio_ready >= cnt and (not explain or explain_ready >= cnt),
    }


@app.post("/api/tts/prefetch")
async def api_prefetch(body: PrefetchBody):
    global _warm_target
    meta = get_meta(body.book_id)
    voice_obj = _validate_voice(body.voice)
    n = len(meta["sentences"])
    indices = sorted({i for i in body.indices if 0 <= i < n})
    if len(indices) > 64:
        indices = indices[:64]
    audio_manager.prefetch(
        body.book_id, meta["sentences"], indices, voice_obj["id"], seq=body.seq
    )
    cur = _warm_target
    stale = (
        body.seq is not None
        and cur is not None
        and cur.get("book_id") == body.book_id
        and cur.get("seq") is not None
        and body.seq < cur["seq"]
    )
    if not stale:
        _warm_target = {
            "book_id": body.book_id,
            "sentences": meta["sentences"],
            "indices": indices[: config.EXPLAIN_AHEAD] if body.explain else [],
            "grammar": bool(body.grammar),
            "voice_id": voice_obj["id"],
            "seq": body.seq,
        }
        _warm_event.set()
    return {"ok": True, "queued": indices}


# --------------------------------------------------------------------------
# Explanations
# --------------------------------------------------------------------------

def _explain_is_stale(book_id: str, seq: int | None) -> bool:
    if seq is None:
        return False
    return (
        seq < _explain_latest.get(book_id, -1)
        or seq <= _explain_cancelled.get(book_id, -1)
    )


async def _wait_for_tts_batch(
    request: Request,
    book_id: str,
    seq: int | None,
) -> None:
    """Wait for any in-flight TTS batch before an immediate explanation runs.

    `reserve_explanation()` already prevents new prefetch batches from
    starting; this lets the current batch finish so Ollama does not overlap
    with TTS on the GPU. Urgent audio requests still preempt while waiting.
    """
    while audio_manager.tts_batch_busy():
        if _explain_is_stale(book_id, seq):
            raise HTTPException(status_code=409, detail="解释请求已取消")
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="解释请求已取消")
        await asyncio.sleep(0.05)


def _raise_if_explain_stale(book_id: str, seq: int | None) -> None:
    if _explain_is_stale(book_id, seq):
        raise HTTPException(status_code=409, detail="解释请求已取消")


class ExplainCancelBody(BaseModel):
    book_id: str
    seq: int


@app.post("/api/explain/cancel")
async def api_explain_cancel(body: ExplainCancelBody):
    cur = _explain_cancelled.get(body.book_id, -1)
    if body.seq > cur:
        _explain_cancelled[body.book_id] = body.seq
    return {"ok": True}


async def _acquire_explanation_turn(
    request: Request,
    voice_id: str,
    text: str,
    book_id: str,
    seq: int | None,
) -> None:
    """Hold a playback-time explanation until audio synthesis can yield.

    While the reader is playing, buffered TTS batches have priority on the GPU.
    The explanation request waits here (without calling Ollama) until a TTS
    batch boundary where enough audio is buffered ahead (or the TTS worker is
    fully caught up) and the current sentence's audio is cached. If the reader
    moves on and aborts/supersedes the request, it leaves the queue without
    doing any wasted LLM work or delaying TTS. On success the caller holds an
    explanation turn and must call `audio_manager.end_explanation()`.
    """
    audio_manager.note_explanation_waiting(voice_id, text)
    try:
        while not audio_manager.try_begin_explanation(voice_id, text):
            if _explain_is_stale(book_id, seq):
                raise HTTPException(status_code=409, detail="解释请求已取消")
            if await request.is_disconnected():
                raise HTTPException(status_code=499, detail="解释请求已取消")
            await asyncio.sleep(0.1)
    finally:
        audio_manager.clear_explanation_waiting()


@app.get("/api/books/{book_id}/explain/{index}")
async def api_explain(
    book_id: str,
    index: int,
    request: Request,
    voice: Optional[str] = Query(default=None),
    grammar: bool = Query(default=True),
    defer: bool = Query(default=False),
    seq: Optional[int] = Query(default=None),
):
    meta = get_meta(book_id)
    sentences = meta["sentences"]
    if index < 0 or index >= len(sentences):
        raise HTTPException(status_code=404, detail="句子索引超出范围")
    if seq is not None:
        if seq > _explain_latest.get(book_id, -1):
            _explain_latest[book_id] = seq
        _raise_if_explain_stale(book_id, seq)
    text = sentences[index]["text"]
    prev_text = sentences[index - 1]["text"] if index > 0 else None
    t0 = time.monotonic()
    # Cached explanations return immediately and never wait behind TTS.
    cached = explainer.cached(text, grammar)
    if cached is not None:
        return cached

    # If the background prefetch loop currently owns the LLM turn, poll for
    # this explanation to appear in the cache instead of blocking behind the
    # whole prefetch batch: the requested sentence is generated first, so the
    # panel can show it as soon as it is ready.
    while explain_lock.locked():
        _raise_if_explain_stale(book_id, seq)
        if await request.is_disconnected():
            raise HTTPException(status_code=499, detail="解释请求已取消")
        cached = explainer.cached(text, grammar)
        if cached is not None:
            return cached
        await asyncio.sleep(0.08)

    await explain_lock.acquire()
    try:
        _raise_if_explain_stale(book_id, seq)
        cached = explainer.cached(text, grammar)
        if cached is not None:
            return cached
        held_turn = False
        try:
            if defer:
                voice_obj = _validate_voice(voice)
                await _acquire_explanation_turn(
                    request, voice_obj["id"], text, book_id, seq
                )
                held_turn = True
            else:
                audio_manager.reserve_explanation()
                held_turn = True
                await _wait_for_tts_batch(request, book_id, seq)
                # Re-check after waiting: a stale/aborted request must not
                # call Ollama.
                _raise_if_explain_stale(book_id, seq)
                if await request.is_disconnected():
                    raise HTTPException(status_code=499, detail="解释请求已取消")
            waited = time.monotonic()
            result = await explainer.explain(
                text,
                prev_text,
                include_grammar=grammar,
                book_id=book_id,
                index=index,
            )
            print(
                f"[explain] index={index} grammar={grammar} defer={defer} "
                f"waited={waited - t0:.1f}s generate={time.monotonic() - waited:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            return result
        except ExplainError as exc:
            raise HTTPException(status_code=503, detail=str(exc))
        finally:
            if held_turn:
                audio_manager.end_explanation()
    finally:
        explain_lock.release()


# --------------------------------------------------------------------------
# Static frontend
# --------------------------------------------------------------------------

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(
        WEB_DIR / "index.html",
        headers={"Cache-Control": "no-cache"},
    )


if __name__ == "__main__":
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="PDF 伴读本地服务")
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        "server.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
