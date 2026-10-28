"""
Turn DeepSeek-OCR2 page transcriptions (generate_ocr_transcripts.py output) into stage-1 OCR
pretraining samples in the projector JSONL format (image_path / user_prompt / target_response).

Each page is cut into consecutive chunks of at most --chunk_tokens Qwen tokens, packed line by
line (a line longer than a chunk is split on token boundaries). Chunk 0 asks for the page text
from the start; chunk k>0 quotes the tail of chunk k-1 so the target is well defined:

  chunk 0 : "Transcribe the text in this document.\nText: "
  chunk k : "Transcribe the text in this document, continuing after: \"<tail>\"\nText: "

Pages that hit the generation limit (usually a repetition loop) or are empty are dropped.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
from typing import List

from transformers import AutoTokenizer

PROMPT_FIRST = "Transcribe the text in this document.\nText: "
PROMPT_CONT = 'Transcribe the text in this document, continuing after: "{tail}"\nText: '


def _chunks(text: str, tok, chunk_tokens: int) -> List[str]:
    n_tok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    out: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for line in text.split("\n"):
        ln = n_tok(line + "\n")
        if ln > chunk_tokens:  # very long line: flush, then split it on token boundaries
            if cur:
                out.append("\n".join(cur))
                cur, cur_len = [], 0
            ids = tok(line, add_special_tokens=False)["input_ids"]
            for i in range(0, len(ids), chunk_tokens):
                out.append(tok.decode(ids[i : i + chunk_tokens]))
            continue
        if cur and cur_len + ln > chunk_tokens:
            out.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += ln
    if cur:
        out.append("\n".join(cur))
    return [c.strip() for c in out if c.strip()]


def _tail(text: str, tok, tail_tokens: int) -> str:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return tok.decode(ids[-tail_tokens:]).strip().replace("\n", " ").replace('"', "'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcripts", nargs="+", required=True, help="Transcript JSONL files or globs")
    ap.add_argument("--images_from", required=True, help="Projector JSONL whose image_path set selects the pages (train or val)")
    ap.add_argument("--qwen_tokenizer", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--chunk_tokens", type=int, default=384)
    ap.add_argument("--tail_tokens", type=int, default=24)
    ap.add_argument("--max_chunks_per_page", type=int, default=4)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.qwen_tokenizer)
    keep = {json.loads(l)["image_path"] for l in open(args.images_from, encoding="utf-8") if l.strip()}

    pages = {}
    for pattern in args.transcripts:
        for path in sorted(glob.glob(pattern)):
            for line in open(path, encoding="utf-8"):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row["image_path"] in keep:
                    pages[row["image_path"]] = row

    rows, n_hit_max, n_empty, n_truncated = [], 0, 0, 0
    for image_path in sorted(pages):
        row = pages[image_path]
        if row.get("hit_max"):
            n_hit_max += 1
            continue
        chunks = _chunks(row["text"], tok, args.chunk_tokens)
        if not chunks:
            n_empty += 1
            continue
        if len(chunks) > args.max_chunks_per_page:
            n_truncated += 1
            chunks = chunks[: args.max_chunks_per_page]
        for k, chunk in enumerate(chunks):
            prompt = PROMPT_FIRST if k == 0 else PROMPT_CONT.format(tail=_tail(chunks[k - 1], tok, args.tail_tokens))
            rows.append({"image_path": image_path, "user_prompt": prompt, "target_response": chunk, "id": f"{image_path}#{k}"})

    random.Random(42).shuffle(rows)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[ocr-pretrain] pages: wanted={len(keep)} transcribed={len(pages)} dropped_hit_max={n_hit_max} "
        f"dropped_empty={n_empty} truncated_to_{args.max_chunks_per_page}_chunks={n_truncated} -> samples={len(rows)} "
        f"({args.out_jsonl})"
    )


if __name__ == "__main__":
    main()
