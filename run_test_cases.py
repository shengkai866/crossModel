from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Allow running as a script: `python ocr_to_qwen/run_test_cases.py ...`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass
class TestCase:
    id: str
    question: str
    image_url: Optional[str] = None
    image_path: Optional[str] = None  # local path (resolved)


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _ensure_dir(p: str) -> Path:
    d = Path(p)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(url: str, out_path: Path, *, timeout_sec: int = 60) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as r:
        data = r.read()
    out_path.write_bytes(data)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _coerce_str(x: Any) -> str:
    return str(x) if x is not None else ""


def _case_from_row(row: Dict[str, Any], *, idx: int) -> TestCase:
    cid = _coerce_str(row.get("id") or row.get("_id") or row.get("docId") or f"idx{idx}")
    q = _coerce_str(row.get("question") or row.get("query") or row.get("user_prompt") or "").strip()
    if not q:
        raise ValueError(f"Missing question in row idx={idx}")

    # Prefer explicit image_url; fallback to common keys
    image_url = row.get("image_url") or row.get("url") or row.get("imageUrl")
    image_path = row.get("image_path") or row.get("imagePath") or row.get("path")
    if image_url is not None:
        image_url = _coerce_str(image_url).strip() or None
    if image_path is not None:
        image_path = _coerce_str(image_path).strip() or None

    return TestCase(id=cid, question=q, image_url=image_url, image_path=image_path)


def _materialize_hf_image_to_file(
    img: Any,
    *,
    out_dir: Path,
    case_id: str,
    default_ext: str = "png",
) -> str:
    """
    HF `datasets` image feature may be:
      - dict with "path"
      - PIL.Image.Image
    """
    if isinstance(img, dict) and img.get("path"):
        return str(img["path"])

    # PIL.Image.Image
    if hasattr(img, "save"):
        out_path = out_dir / f"{case_id}.{default_ext}"
        if not out_path.exists():
            img.save(out_path)
        return str(out_path)

    raise ValueError(f"Unsupported HF image type: {type(img)}")


def _load_cases_from_hf(
    *,
    repo_id: str,
    name: Optional[str],
    split: str,
    cache_dir: Optional[str],
    indices: Optional[List[int]],
    limit: Optional[int],
    image_out_dir: Path,
    image_field: str = "image",
    question_field: str = "question",
    id_field: str = "docId",
) -> List[TestCase]:
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError("Missing dependency: `datasets`. Install with `pip install datasets`.") from e

    ds = load_dataset(repo_id, name, split=split, cache_dir=cache_dir)
    if indices:
        ds = ds.select(indices)
    elif limit is not None:
        ds = ds.select(range(min(int(limit), len(ds))))

    out: List[TestCase] = []
    for i, item in enumerate(ds):
        cid = _coerce_str(item.get(id_field) or f"idx{i}")
        question = _coerce_str(item.get(question_field) or "").strip()
        if not question:
            continue
        img = item.get(image_field)
        if img is None:
            continue
        local_path = _materialize_hf_image_to_file(img, out_dir=image_out_dir, case_id=cid)
        out.append(TestCase(id=cid, question=question, image_path=local_path))
    return out


def _resolve_and_download_images(cases: List[TestCase], *, image_out_dir: Path) -> List[TestCase]:
    resolved: List[TestCase] = []
    for tc in cases:
        if tc.image_path and Path(tc.image_path).exists():
            resolved.append(tc)
            continue

        if tc.image_url:
            # derive filename
            ext = "png"
            url_lower = tc.image_url.lower()
            for e in ("jpg", "jpeg", "png", "webp"):
                if url_lower.endswith("." + e):
                    ext = "jpg" if e == "jpeg" else e
                    break
            fname = f"{tc.id}_{_sha1(tc.image_url)[:10]}.{ext}"
            out_path = image_out_dir / fname
            _download(tc.image_url, out_path)
            resolved.append(TestCase(id=tc.id, question=tc.question, image_url=tc.image_url, image_path=str(out_path)))
            continue

        raise ValueError(f"TestCase {tc.id} has no usable image_path or image_url")
    return resolved


def _write_report_md(path: str, cases: List[TestCase]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# DocVQA Test Cases\n")
    lines.append(f"- Total: **{len(cases)}**\n")
    lines.append("\n---\n")
    for i, tc in enumerate(cases):
        lines.append(f"## {i+1}. {tc.id}\n")
        lines.append(f"- **question**: {tc.question}\n")
        if tc.image_url:
            lines.append(f"- **image_url**: `{tc.image_url}`\n")
        lines.append(f"- **image_path**: `{tc.image_path}`\n")
        lines.append("\n")
    p.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare DocVQA test cases (download images, emit report).")

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cases_jsonl", help="User-defined testcases JSONL (question + image_url/path).")
    src.add_argument("--hf_repo_id", help="Load testcases from HF dataset repo_id (e.g. lmms-lab/DocVQA).")

    ap.add_argument("--hf_name", default="DocVQA", help="HF dataset config/subset name")
    ap.add_argument("--hf_split", default="test", help="HF split (default: test)")
    ap.add_argument("--hf_cache_dir", default=None, help="HF datasets cache_dir")
    ap.add_argument("--hf_indices", default=None, help="Comma-separated indices to select from HF split")
    ap.add_argument("--hf_limit", type=int, default=20, help="Take first N samples if indices not set")
    ap.add_argument("--hf_image_field", default="image", help="HF image field name (default: image)")
    ap.add_argument("--hf_question_field", default="question", help="HF question field name (default: question)")
    ap.add_argument("--hf_id_field", default="docId", help="HF id field name (default: docId)")

    ap.add_argument("--image_out_dir", default="test_case_images", help="Where to store downloaded/saved images")
    ap.add_argument("--out_jsonl", default="test_cases.resolved.jsonl", help="Output JSONL with resolved local image_path")
    ap.add_argument("--out_report_md", default="test_cases.report.md", help="Output markdown report")
    args = ap.parse_args()

    image_out_dir = _ensure_dir(args.image_out_dir)

    if args.cases_jsonl:
        rows = _read_jsonl(args.cases_jsonl)
        cases = [_case_from_row(r, idx=i) for i, r in enumerate(rows)]
        cases = _resolve_and_download_images(cases, image_out_dir=image_out_dir)
    else:
        indices = None
        if args.hf_indices:
            indices = [int(x.strip()) for x in args.hf_indices.split(",") if x.strip()]
        cases = _load_cases_from_hf(
            repo_id=args.hf_repo_id,
            name=args.hf_name,
            split=args.hf_split,
            cache_dir=args.hf_cache_dir,
            indices=indices,
            limit=args.hf_limit,
            image_out_dir=image_out_dir,
            image_field=args.hf_image_field,
            question_field=args.hf_question_field,
            id_field=args.hf_id_field,
        )

    out_rows = []
    for tc in cases:
        out_rows.append(
            {
                "id": tc.id,
                "question": tc.question,
                "image_url": tc.image_url,
                "image_path": tc.image_path,
            }
        )

    _write_jsonl(args.out_jsonl, out_rows)
    _write_report_md(args.out_report_md, cases)
    print(f"Wrote: {args.out_jsonl}")
    print(f"Wrote: {args.out_report_md}")


if __name__ == "__main__":
    main()

