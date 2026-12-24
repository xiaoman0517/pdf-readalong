"""Chinese explanation + grammar points via local Ollama LLM, cached on disk."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
import threading
import time
from datetime import datetime

import httpx

from . import config


class ExplainError(Exception):
    pass


_SYSTEM_PROMPT = """你是一位细致、耐心的英语精读老师，帮助中文读者读懂英文原版书。
请根据给定的英文句子，用简体中文输出 JSON（只输出 JSON，不要任何额外说明），格式如下：
{
  "translation": "忠实、通顺、自然的中文翻译",
  "vocab": [{"word": "原句中的单词或短语", "meaning": "在此语境下的中文释义"}],
  "grammar": [{"point": "语法点名称（简短，可中英对照）", "explanation": "用通俗易懂的中文解释这个语法现象在本句中的作用，并引用句中的关键词"}]
}
要求：
1. grammar 给 1-3 条最值得注意的语法点（如从句、非谓语、倒装、虚拟语气、时态、固定搭配等），避免空泛。
2. vocab 给 2-4 个对中级读者有价值的单词或短语，跳过 the/and/of 等过于基础的词。
3. translation 要读起来像地道中文，同时忠实原意；如果有比喻或文学化表达，可稍作润色。
4. 所有字段都必须是非空字符串；没有把握时给出最合理的解释。"""

_SYSTEM_PROMPT_NO_GRAMMAR = """你是一位细致、耐心的英语精读老师，帮助中文读者读懂英文原版书。
请根据给定的英文句子，用简体中文输出 JSON（只输出 JSON，不要任何额外说明），格式如下：
{
  "translation": "忠实、通顺、自然的中文翻译",
  "vocab": [{"word": "原句中的单词或短语", "meaning": "在此语境下的中文释义"}]
}
要求：
1. vocab 给 2-4 个对中级读者有价值的单词或短语，跳过 the/and/of 等过于基础的词。
2. translation 要读起来像地道中文，同时忠实原意；如果有比喻或文学化表达，可稍作润色。
3. 所有字段都必须是非空字符串；没有把握时给出最合理的解释。
4. 只输出 translation 和 vocab，不要生成语法点解释。"""


def _cache_key(text: str, include_grammar: bool = True) -> str:
    # Grammar-on keeps the original key so existing explanation caches stay valid.
    suffix = "" if include_grammar else "|nogrammar"
    raw = f"{config.OLLAMA_MODEL}|zh-v1{suffix}|{text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _cache_path(text: str, include_grammar: bool = True):
    return config.EXPLAIN_DIR / f"{_cache_key(text, include_grammar)}.json"


def _archive_path():
    return config.EXPLAIN_DIR / "llm_outputs.jsonl"


_archive_lock = threading.Lock()


def _archive_output(
    *,
    text: str,
    prev_text: str | None,
    result: dict,
    raw: str,
    book_id: str | None,
    index: int | None,
    include_grammar: bool = True,
) -> None:
    """Append one newly generated LLM output to a human-readable JSONL archive."""
    record = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "book_id": book_id,
        "index": index,
        "model": config.OLLAMA_MODEL,
        "include_grammar": include_grammar,
        "text": text,
        "prev_text": prev_text,
        "result": result,
        "raw": raw,
        "cache_key": _cache_key(text, include_grammar),
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    try:
        with _archive_lock, _archive_path().open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
    except OSError as exc:
        # Archiving is a convenience; never fail an explanation because of it.
        print(f"[explain] failed to append archive: {exc}", file=sys.stderr, flush=True)


def _extract_json(content: str) -> dict:
    content = (content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)
        if not m:
            raise ExplainError("模型返回内容不是合法 JSON")
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise ExplainError(f"模型返回 JSON 解析失败: {exc}") from exc


def _normalize(data: dict, include_grammar: bool = True) -> dict:
    if not isinstance(data, dict):
        raise ExplainError("模型返回结构异常")
    translation = data.get("translation")
    if isinstance(translation, list):
        translation = "".join(str(x) for x in translation)
    translation = str(translation or "").strip()

    def clean_list(items, keys, limit):
        out = []
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            return out
        for it in items:
            if isinstance(it, str):
                it = {keys[0]: it, keys[1]: ""}
            if not isinstance(it, dict):
                continue
            a = str(it.get(keys[0]) or "").strip()
            b = str(it.get(keys[1]) or "").strip()
            if not a and not b:
                continue
            out.append({keys[0]: a or b, keys[1]: b})
            if len(out) >= limit:
                break
        return out

    grammar = (
        clean_list(data.get("grammar"), ("point", "explanation"), 4)
        if include_grammar
        else []
    )
    vocab = clean_list(data.get("vocab"), ("word", "meaning"), 5)
    if not translation and not grammar and not vocab:
        raise ExplainError("模型未返回有效解释")
    return {"translation": translation, "grammar": grammar, "vocab": vocab}


def _prompt(text: str, prev_text: str | None) -> str:
    parts = []
    if prev_text:
        parts.append(f"【上一句，仅供理解上下文】{prev_text}")
    parts.append(f"【当前句子】{text}")
    parts.append("请输出 JSON。")
    return "\n".join(parts)


class Explainer:
    def __init__(self) -> None:
        self.model = config.OLLAMA_MODEL
        self._inflight: dict[str, asyncio.Task] = {}

    async def _chat(self, messages: list[dict], format_json: bool = True, num_predict: int = 800) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "messages": messages,
            "options": {
                "temperature": 0.2,
                "top_p": 0.9,
                "num_ctx": config.OLLAMA_NUM_CTX,
                "num_predict": num_predict,
            },
        }
        if format_json:
            payload["format"] = "json"
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=3.0)) as client:
                r = await client.post(f"{config.OLLAMA_URL}/api/chat", json=payload)
                r.raise_for_status()
                data = r.json()
        except httpx.ConnectError as exc:
            raise ExplainError(
                f"无法连接本地 Ollama（{config.OLLAMA_URL}），请先启动 ollama serve"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ExplainError("本地模型解释超时，请稍后重试") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300]
            raise ExplainError(f"Ollama 返回错误：{detail}") from exc
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"调用本地模型失败：{exc}") from exc
        return str((data.get("message") or {}).get("content") or "")

    async def check_status(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(2.0)) as client:
                r = await client.get(f"{config.OLLAMA_URL}/api/tags")
                r.raise_for_status()
                models = [m.get("name", "") for m in r.json().get("models", [])]
            target = self.model
            ok = any(
                m == target or m == f"{target}:latest" or m.split(":")[0] == target.split(":")[0]
                for m in models
            )
            return {"ok": ok, "model": self.model, "models": models}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "model": self.model, "error": str(exc), "models": []}

    async def unload(self) -> None:
        """Ask Ollama to unload the explanation model and free its VRAM.

        Safe to call even when Ollama is offline or the model is not loaded;
        the next explanation request will load it again automatically.
        """
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=2.0)) as client:
                await client.post(
                    f"{config.OLLAMA_URL}/api/generate",
                    json={"model": self.model, "keep_alive": 0},
                )
        except Exception:  # noqa: BLE001
            pass

    async def warmup(self) -> None:
        """Load the Ollama model into GPU memory in the background."""
        try:
            await self._chat(
                [{"role": "user", "content": "Reply with the single word: ok"}],
                format_json=False,
                num_predict=8,
            )
        except Exception:  # noqa: BLE001
            pass

    def count_cached(self, texts, include_grammar: bool = True) -> int:
        """Count how many of `texts` already have a cached explanation.

        Lists the cache directory once instead of doing one filesystem stat per
        sentence; used by the bulk-cache progress endpoint that the UI polls.
        """
        try:
            names = {
                p.name for p in config.EXPLAIN_DIR.iterdir() if p.name.endswith(".json")
            }
        except OSError:
            return 0
        memo: dict[str, bool] = {}
        count = 0
        for raw in texts:
            text = str(raw).strip()
            hit = memo.get(text)
            if hit is None:
                hit = f"{_cache_key(text, include_grammar)}.json" in names
                memo[text] = hit
            if hit:
                count += 1
        return count

    def is_cached(self, text: str, include_grammar: bool = True) -> bool:
        """Cheap existence check used by prefetch readiness polling."""
        return _cache_path(text.strip(), include_grammar).exists()

    def cached(self, text: str, include_grammar: bool = True) -> dict | None:
        """Return a cached explanation without calling Ollama, if available."""
        text = text.strip()
        path = _cache_path(text, include_grammar)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    async def explain(
        self,
        text: str,
        prev_text: str | None = None,
        *,
        include_grammar: bool = True,
        book_id: str | None = None,
        index: int | None = None,
    ) -> dict:
        text = text.strip()
        cached = self.cached(text, include_grammar)
        if cached is not None:
            return cached
        path = _cache_path(text, include_grammar)

        key = _cache_key(text, include_grammar)
        task = self._inflight.get(key)
        if task is None or task.done():
            task = asyncio.create_task(
                self._generate(
                    text,
                    prev_text,
                    path,
                    include_grammar=include_grammar,
                    book_id=book_id,
                    index=index,
                )
            )
            self._inflight[key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._inflight.get(key) is task and not task.cancelled():
                # keep result cached on disk; drop in-flight reference
                self._inflight.pop(key, None)

    async def _generate(
        self,
        text: str,
        prev_text: str | None,
        path,
        *,
        include_grammar: bool = True,
        book_id: str | None = None,
        index: int | None = None,
    ) -> dict:
        system_prompt = _SYSTEM_PROMPT if include_grammar else _SYSTEM_PROMPT_NO_GRAMMAR
        num_predict = 800 if include_grammar else 480
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _prompt(text, prev_text)},
        ]
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                content = await self._chat(messages, num_predict=num_predict)
                result = _normalize(_extract_json(content), include_grammar)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                tmp.replace(path)
                _archive_output(
                    text=text,
                    prev_text=prev_text,
                    result=result,
                    raw=content,
                    book_id=book_id,
                    index=index,
                    include_grammar=include_grammar,
                )
                return result
            except ExplainError as exc:
                last_err = exc
                if attempt == 0:
                    await asyncio.sleep(0.2)
                    continue
        raise last_err or ExplainError("解释生成失败")
