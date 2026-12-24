"""Download open-licensed reference voices for Qwen3-TTS voice cloning.

Source dataset: RPGForgeAI/librivox-character-voices on Hugging Face.
Each voice becomes three files in the reference-voices directory:
  <name>.wav   reference clip (24 kHz mono)
  <name>.txt   exact transcript of the clip
  <name>.json  label / source / license metadata

Examples:
  python tools/fetch_open_voices.py --list
  python tools/fetch_open_voices.py --search "warm british female"
  python tools/fetch_open_voices.py --download-defaults
  python tools/fetch_open_voices.py --add <dataset_id> --name open_en_custom --label "开源 · 自定义"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
import wave
from pathlib import Path

DATASET = "RPGForgeAI/librivox-character-voices"
_ENDPOINTS = [
    e.rstrip("/")
    for e in (
        os.environ.get("HF_ENDPOINT", ""),
        "https://huggingface.co",
        "https://hf-mirror.com",
    )
    if e
]
_BASE: str | None = None


def _base() -> str:
    """Pick the first reachable Hugging Face endpoint (supports hf-mirror)."""
    global _BASE
    if _BASE:
        return _BASE
    seen = []
    for endpoint in _ENDPOINTS:
        if endpoint in seen:
            continue
        seen.append(endpoint)
        probe = f"{endpoint}/datasets/{DATASET}/resolve/main/README.md"
        try:
            req = urllib.request.Request(probe, headers={"User-Agent": "readalong-voice-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status == 200:
                    _BASE = endpoint
                    return endpoint
        except Exception:  # noqa: BLE001
            continue
    raise SystemExit(
        "无法访问 Hugging Face（已尝试：" + "、".join(seen) + "）。"
        "可设置环境变量 HF_ENDPOINT 指向可用镜像后重试。"
    )


def _meta_url() -> str:
    return f"{_base()}/datasets/{DATASET}/resolve/main/metadata.jsonl"


def _audio_url(file_name: str) -> str:
    return f"{_base()}/datasets/{DATASET}/resolve/main/{urllib.parse.quote(file_name)}"

READALONG_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = READALONG_DIR.parent
CACHE_DIR = Path(os.environ.get("READALONG_CACHE", str(READALONG_DIR / "cache")))
REFS_DIR = Path(os.environ.get("READALONG_REFS", str(REPO_ROOT / "reference_voices")))
INDEX_PATH = CACHE_DIR / "voice_index" / "librivox_character_voices.jsonl"

# Curated English reading voices. CC0 = public domain; CC BY 4.0 needs credit.
DEFAULTS = [
    {
        "id": "N7zwl7HD2TNCLUin7uOS7",
        "name": "open_en_f_warm",
        "label": "开源 · 英文女声 · 温柔讲故事 (CC0)",
    },
    {
        "id": "1sSdhMEt5QO8LsKdh4A3Y",
        "name": "open_en_f_brit",
        "label": "开源 · 英文女声 · 英式清晰 (CC0)",
    },
    {
        "id": "MBQ7meG2NLrQaRlkuxLl-",
        "name": "open_en_m_warm",
        "label": "开源 · 英文男声 · 沉稳男中音 (CC0)",
    },
    {
        "id": "zmwhiZpCHuKFtMNcquKAA",
        "name": "open_en_m_scholar",
        "label": "开源 · 英文男声 · 低沉学者 (CC0)",
    },
    {
        "id": "rLEIhyhkHEoH7ZfozvdvG",
        "name": "open_en_f_vctk",
        "label": "开源 · 英文女声 · 英式低沉 (CC BY 4.0)",
    },
    {
        "id": "2nSVJTsy9-yrBtbPuVsDz",
        "name": "open_en_m_vctk",
        "label": "开源 · 英文男声 · 英式深沉 (CC BY 4.0)",
    },
]


def _download(url: str, dest: Path, *, timeout: float = 120.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "readalong-voice-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def load_index(force: bool = False) -> list[dict]:
    if force or not INDEX_PATH.exists():
        url = _meta_url()
        print(f"下载音色索引 {url} ...", file=sys.stderr)
        _download(url, INDEX_PATH)
    rows = []
    with INDEX_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def find_row(rows: list[dict], dataset_id: str) -> dict:
    for row in rows:
        if row.get("id") == dataset_id:
            return row
    raise SystemExit(f"在数据集中找不到 id={dataset_id}")


def _print_row(row: dict) -> None:
    style = ", ".join(row.get("style") or [])
    print(
        f"{row['id']}  {row.get('gender')}/{row.get('age')}/{row.get('delivery')} "
        f"{row.get('duration_s')}s  {row.get('source')}  {row.get('license')}\n"
        f"    {row.get('description')}\n"
        f"    tags: {style}\n"
        f"    text: {str(row.get('transcript') or '')[:110]}"
    )


def install_voice(row: dict, name: str, label: str, *, force: bool = False) -> Path:
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = REFS_DIR / f"{name}.wav"
    txt_path = REFS_DIR / f"{name}.txt"
    meta_path = REFS_DIR / f"{name}.json"
    if wav_path.exists() and txt_path.exists() and not force:
        print(f"已存在，跳过：{wav_path}（加 --force 覆盖）")
        return wav_path

    file_name = row.get("file_name") or f"data/{row['id']}.wav"
    url = _audio_url(file_name)
    print(f"下载 {row['id']} -> {wav_path.name} ...")
    _download(url, wav_path)

    with wave.open(str(wav_path), "rb") as w:
        duration = round(w.getnframes() / w.getframerate(), 2)
        sr = w.getframerate()
    transcript = str(row.get("transcript") or "").strip()
    if not transcript:
        raise SystemExit(f"音色 {row['id']} 没有转录文本，无法用于克隆")
    txt_path.write_text(transcript + "\n", encoding="utf-8")

    meta = {
        "label": label,
        "dataset": DATASET,
        "dataset_id": row["id"],
        "source_url": f"https://huggingface.co/datasets/{DATASET}",
        "audio_url": url,
        "license": row.get("license"),
        "source": row.get("source"),
        "book": row.get("book"),
        "reader": row.get("reader"),
        "speaker": row.get("speaker"),
        "gender": row.get("gender"),
        "age": row.get("age"),
        "delivery": row.get("delivery"),
        "description": row.get("description"),
        "style": row.get("style"),
        "duration_s": duration,
        "sample_rate": sr,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"完成：{name}（{duration}s，{sr}Hz，{row.get('license')}）")
    return wav_path


def write_credits(rows_by_id: dict[str, dict]) -> None:
    """Write OPEN_VOICES.md with attribution for every installed open voice."""
    entries = []
    for meta_path in sorted(REFS_DIR.glob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("dataset") != DATASET:
            continue
        entries.append((meta_path.stem, meta))
    if not entries:
        return
    lines = [
        "# 开源参考音色",
        "",
        "这些音色来自 Hugging Face 数据集 "
        "[RPGForgeAI/librivox-character-voices](https://huggingface.co/datasets/RPGForgeAI/librivox-character-voices)，",
        "仅作为 Qwen3-TTS 声音克隆的参考音频。请勿用于冒充原作者或真实人物。",
        "",
        "| 文件 | 名称 | 来源 | 许可 | 说明 |",
        "|---|---|---|---|---|",
    ]
    for stem, meta in entries:
        row = rows_by_id.get(meta.get("dataset_id"), {})
        origin = meta.get("source") or ""
        if meta.get("book"):
            origin += f"《{meta['book']}》"
        if meta.get("reader"):
            origin += f" / {meta['reader']}"
        if meta.get("speaker"):
            origin += f" / {meta['speaker']}"
        desc = (meta.get("description") or "").replace("|", "/")
        lines.append(
            f"| `{stem}.wav` | {meta.get('label', '')} | {origin.strip()} | "
            f"{meta.get('license', '')} | {desc} |"
        )
    lines += [
        "",
        "- **CC0 1.0**：LibriVox 戏剧朗读片段，公共领域，无需署名（仍在此致谢 LibriVox 志愿者）。",
        "- **CC BY 4.0**：LibriTTS-R（Koizumi et al., 2023）与 CSTR VCTK Corpus"
        "（Yamagishi, Veaux and MacDonald, University of Edinburgh, 2019），使用时请保留署名。",
        "",
    ]
    (REFS_DIR / "OPEN_VOICES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载开源英文参考音色供 Qwen3-TTS 克隆")
    parser.add_argument("--list", action="store_true", help="列出内置的几个推荐音色")
    parser.add_argument("--search", help="按关键词搜索数据集（描述/标签/文本/性别/口音）")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--cc0-only", action="store_true", help="搜索时只保留 CC0 音色")
    parser.add_argument("--download-defaults", action="store_true", help="下载内置的 6 个推荐音色")
    parser.add_argument("--add", metavar="DATASET_ID", help="按数据集 id 下载单个音色")
    parser.add_argument("--name", help="保存到 reference_voices 的文件名（不含扩展名）")
    parser.add_argument("--label", help="设置里显示的名称")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的同名文件")
    args = parser.parse_args()

    rows = load_index(force=False)
    by_id = {r["id"]: r for r in rows}

    if args.list:
        for item in DEFAULTS:
            row = by_id.get(item["id"])
            print(f"\n=== {item['name']} | {item['label']} ===")
            if row:
                _print_row(row)
            else:
                print("  (数据集中未找到该 id)")
        print("\n运行 --download-defaults 下载以上全部音色。")
        return

    if args.search:
        terms = [t for t in args.search.lower().split() if t]
        hits = []
        for r in rows:
            if args.cc0_only and r.get("license") != "cc0-1.0":
                continue
            hay = " ".join(
                [
                    str(r.get("description") or ""),
                    " ".join(r.get("style") or []),
                    str(r.get("transcript") or ""),
                    str(r.get("gender") or ""),
                    str(r.get("source") or ""),
                    str(r.get("delivery") or ""),
                ]
            ).lower()
            if all(t in hay for t in terms):
                hits.append(r)
        print(f"匹配 {len(hits)} 个，显示前 {min(args.limit, len(hits))} 个：")
        for r in hits[: args.limit]:
            print()
            _print_row(r)
        if hits:
            print(f"\n用 --add <id> --name open_en_xxx --label \"开源 · 名称\" 下载。")
        return

    if args.download_defaults:
        for item in DEFAULTS:
            row = find_row(rows, item["id"])
            install_voice(row, item["name"], item["label"], force=args.force)
        write_credits(by_id)
        return

    if args.add:
        row = find_row(rows, args.add)
        name = args.name or f"open_{row['id'][:8].lower()}"
        label = args.label or f"开源 · {row.get('description') or row['id']}"
        install_voice(row, name, label, force=args.force)
        write_credits(by_id)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
