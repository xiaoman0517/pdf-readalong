"""PDF parsing: extract English sentences with per-line bounding boxes.

Uses PyMuPDF word boxes so the frontend can highlight exactly the words of the
sentence currently being read. Designed for single-column text PDFs.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import pymupdf as fitz

_ABBREV = {
    "mr", "mrs", "ms", "dr", "prof", "st", "mt", "gen", "col", "lt", "capt",
    "rev", "hon", "etc", "eg", "e.g", "ie", "i.e", "vs", "no", "vol", "ch",
    "pp", "p", "fig", "jr", "sr", "inc", "ltd", "co", "corp", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}

# Sentence terminator candidates: one or more . ! ? followed by optional closers.
_SENT_END = re.compile(r"[.!?\u2026]+[\"'\u2019\u201d\])]*")
_SPACE = re.compile(r"\s+")

_REPLACEMENTS = {
    "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi",
    "\ufb04": "ffl", "\u00ad": "", "\u200b": "", "\ufeff": "",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "—", "\u2212": "-",
}


def _clean(text: str) -> str:
    for src, dst in _REPLACEMENTS.items():
        if src in text:
            text = text.replace(src, dst)
    # Drop control characters except common whitespace.
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")
    return text


@dataclass
class Line:
    page: int
    block: int
    bbox: tuple[float, float, float, float]
    words: list[tuple[tuple[float, float, float, float], str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(w for _, w in self.words)


@dataclass
class WordSpan:
    start: int
    end: int
    page: int
    line_key: tuple[int, int, int]
    bbox: tuple[float, float, float, float]


def _group_lines(page, pno: int) -> list[Line]:
    raw = page.get_text("words")
    lines: list[Line] = []
    current_key = None
    current: Line | None = None
    for item in raw:
        x0, y0, x1, y1, word, block_no, line_no, _word_no = item[:8]
        # Some PDFs split a visual line into several "lines"; merge by vertical
        # overlap when the block differs. We start with the native grouping.
        key = (block_no, line_no)
        word = _clean(word).strip()
        if not word:
            continue
        bbox = (float(x0), float(y0), float(x1), float(y1))
        if current is None or key != current_key:
            # Try merging with the previous line if it's essentially the same row
            # in the same block.
            merged = False
            if current is not None and block_no == current_key[0]:
                cy = (current.bbox[1] + current.bbox[3]) / 2
                wy = (y0 + y1) / 2
                if abs(cy - wy) < 3.0 and abs(x0 - current.bbox[2]) < 120:
                    current.words.append((bbox, word))
                    b = current.bbox
                    current.bbox = (min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1))
                    merged = True
            if not merged:
                current_key = key
                current = Line(page=pno, block=int(block_no), bbox=bbox, words=[(bbox, word)])
                lines.append(current)
        else:
            current.words.append((bbox, word))
            b = current.bbox
            current.bbox = (min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1))
    return lines


def _is_noise_line(line_text: str) -> bool:
    t = line_text.strip()
    if not t:
        return True
    if not any(ch.isalpha() for ch in t):
        return True
    # Standalone page numbers / roman numerals.
    if re.fullmatch(r"[\dIVXLCDMivxlcdm.\-–—\s]+", t):
        return True
    # Project Gutenberg-style boilerplate markers are often all-caps with no letters? Keep those if long.
    return False


def _is_abbrev_before(text: str, pos: int) -> bool:
    # pos points at the '.' punctuation.
    head = text[max(0, pos - 12):pos]
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", head)
    if not m:
        return False
    token = m.group(1).lower().rstrip(".")
    if token in _ABBREV:
        return True
    if len(token) == 1 and token.isalpha():
        return True  # initials like "J." / "A."
    # Dotted acronyms like "U.S." / "e.g." / "i.e."
    if re.fullmatch(r"[a-z](\.[a-z])+", token) or re.fullmatch(r"[A-Za-z](\.[A-Za-z])+", m.group(1)):
        return True
    return False


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentence char ranges [start, end) (trimmed)."""
    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0

    def push(s: int, e: int) -> None:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))

    for m in _SENT_END.finditer(text):
        end = m.end()
        # Don't split inside decimal numbers or URLs like "3.5" / "Mr." handled below.
        k = end
        while k < n and text[k] in " \t\r\n":
            k += 1
        if k >= n:
            push(start, end)
            start = end
            continue

        nxt = text[k]
        boundary = False
        if nxt.isupper() or nxt.isdigit() or nxt in "\"'([":
            boundary = True
        elif nxt.islower():
            punct = m.group(0).rstrip("\"')]}'\u2019\u201d")
            if "?" in punct or "!" in punct:
                boundary = True
        # Otherwise (lowercase continuation, punctuation, closing bracket) -> keep going.

        if boundary:
            token = m.group(0)
            if token.startswith(".") and _is_abbrev_before(text, m.start()):
                boundary = False
            # Ellipsis with spaced dots " . . . " should not split unless next is uppercase
            # (handled by boundary check already).
        if boundary:
            push(start, end)
            start = end

    if start < n:
        push(start, n)

    # Break overly long "sentences" (missing punctuation, headings merged etc.).
    out: list[tuple[int, int]] = []
    max_len = 700
    for s, e in spans:
        while e - s > max_len:
            window = text[s:s + max_len]
            cut = -1
            for sep in ("; ", " — ", ", ", " "):
                idx = window.rfind(sep)
                if idx > max_len * 0.4:
                    cut = s + idx + (len(sep) if sep != " " else 0)
                    break
            if cut <= s:
                cut = s + max_len
            out.append((s, cut))
            s = cut
            while s < e and text[s].isspace():
                s += 1
        if e > s:
            out.append((s, e))
    return out


def _build_stream(lines: list[Line]) -> tuple[str, list[WordSpan]]:
    parts: list[str] = []
    spans: list[WordSpan] = []
    length = 0
    prev_was_line_end = False
    prev_ended_hyphen = False
    for li, line in enumerate(lines):
        for wi, (bbox, word) in enumerate(line.words):
            if length > 0:
                need_space = True
                if wi == 0 and prev_was_line_end and prev_ended_hyphen:
                    need_space = False
                elif wi == 0 and prev_was_line_end:
                    need_space = True
                if need_space:
                    parts.append(" ")
                    length += 1
            start = length
            parts.append(word)
            length += len(word)
            spans.append(WordSpan(start, length, line.page, (line.page, li, wi), bbox))
        if line.words:
            last_word = line.words[-1][1]
            prev_ended_hyphen = last_word.endswith("-") or last_word.endswith("—")
            prev_was_line_end = True
    return "".join(parts), spans


def _ends_sentence(t: str) -> bool:
    t = t.rstrip()
    while t and t[-1] in "\"')]}\u2019\u201d":
        t = t[:-1].rstrip()
    return bool(t) and t[-1] in ".!?\u2026"


def _split_paragraphs(lines: list[Line]) -> list[list[Line]]:
    """Group lines into paragraphs using vertical gaps and page boundaries."""
    paras: list[list[Line]] = []
    cur: list[Line] = []
    for ln in lines:
        if not cur:
            cur = [ln]
            continue
        prev = cur[-1]
        new_para = False
        if ln.page != prev.page:
            # A new page starts a new paragraph when the previous one clearly
            # finished a sentence (covers chapter headings at page tops).
            new_para = _ends_sentence(prev.text)
        else:
            ph = max(1.0, prev.bbox[3] - prev.bbox[1])
            gap = ln.bbox[1] - prev.bbox[3]
            if gap > 0.55 * ph:
                new_para = True
            elif ln.block != prev.block and gap > 3.0 and _ends_sentence(prev.text):
                new_para = True
        if new_para:
            paras.append(cur)
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        paras.append(cur)
    return paras


def _decode_mime(value: str) -> str:
    """Decode RFC 2047 encoded-words some tools put into PDF metadata / filenames."""
    value = str(value or "").strip()
    if not value or "=?" not in value:
        return value
    try:
        from email.header import decode_header, make_header

        return str(make_header(decode_header(value))).strip()
    except Exception:  # noqa: BLE001
        return value


def _derive_title(doc) -> str:
    """Use PDF metadata title when it is meaningful, else the first page heading."""
    meta_title = _decode_mime((doc.metadata or {}).get("title") or "")
    if 2 <= len(meta_title) <= 140 and any(c.isalpha() for c in meta_title):
        return re.sub(r"\s+", " ", meta_title)
    if doc.page_count:
        for raw in doc[0].get_text("text").splitlines():
            line = re.sub(r"\s+", " ", raw).strip()
            if not line:
                continue
            if 2 <= len(line) <= 140 and any(c.isalpha() for c in line):
                return line
            break
    return ""


def parse_pdf(path: str) -> dict:
    """Parse a PDF into pages + sentences with highlight rectangles."""
    doc = fitz.open(path)
    try:
        pages_meta = []
        all_lines: list[Line] = []
        for pno in range(doc.page_count):
            page = doc[pno]
            rect = page.rect
            pages_meta.append({
                "width": round(rect.width, 2),
                "height": round(rect.height, 2),
            })
            lines = _group_lines(page, pno)
            h = rect.height or 1.0
            for ln in lines:
                y0, y1 = ln.bbox[1], ln.bbox[3]
                in_margin = y1 < h * 0.12 or y0 > h * 0.88
                ln._margin = in_margin  # type: ignore[attr-defined]
            all_lines.extend(lines)

        # Remove repeated running headers / footers across pages.
        pages_count = doc.page_count
        margin_text_pages: dict[str, set[int]] = {}
        for ln in all_lines:
            if getattr(ln, "_margin", False):
                key = _SPACE.sub(" ", ln.text.strip().lower())
                if 0 < len(key) <= 120:
                    margin_text_pages.setdefault(key, set()).add(ln.page)
        repeated = {
            t for t, ps in margin_text_pages.items()
            if len(ps) >= 3 and len(ps) >= pages_count * 0.25
        }

        kept_lines: list[Line] = []
        for ln in all_lines:
            t = ln.text.strip()
            if not t or _is_noise_line(t):
                continue
            key = _SPACE.sub(" ", t.lower())
            if getattr(ln, "_margin", False) and key in repeated:
                continue
            kept_lines.append(ln)

        paragraphs = _split_paragraphs(kept_lines)
        sentences = []
        for para in paragraphs:
            stream, word_spans = _build_stream(para)
            raw_spans = split_sentence_spans(stream)
            for s, e in raw_spans:
                if not any(ch.isalpha() for ch in stream[s:e]):
                    continue
                s2, e2 = s, e
                while s2 < e2 and stream[s2].isspace():
                    s2 += 1
                while e2 > s2 and stream[e2 - 1].isspace():
                    e2 -= 1
                # collapse whitespace for display/LLM/TTS
                text = _SPACE.sub(" ", stream[s2:e2]).strip()

                # group words overlapping the sentence by (page, line)
                rects_by_line: dict[tuple[int, int, int], list[float]] = {}
                for ws in word_spans:
                    if ws.end <= s2 or ws.start >= e2:
                        continue
                    box = rects_by_line.get(ws.line_key)
                    x0, y0, x1, y1 = ws.bbox
                    if box is None:
                        rects_by_line[ws.line_key] = [x0, y0, x1, y1]
                    else:
                        box[0] = min(box[0], x0)
                        box[1] = min(box[1], y0)
                        box[2] = max(box[2], x1)
                        box[3] = max(box[3], y1)
                if not rects_by_line:
                    continue
                ordered = sorted(rects_by_line.items(), key=lambda kv: kv[0])
                rects = []
                first_page = ordered[0][0][0]
                for (page, _li, _wi), (x0, y0, x1, y1) in ordered:
                    rects.append([
                        page,
                        round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2),
                    ])
                sentences.append({
                    "index": len(sentences),
                    "page": first_page,
                    "text": text,
                    "rects": rects,
                })
        # A paragraph split across pages may leave a heading merged; nothing else needed.

        return {
            "title": _derive_title(doc),
            "page_count": pages_count,
            "pages": pages_meta,
            "sentences": sentences,
            "sentence_count": len(sentences),
        }
    finally:
        doc.close()
