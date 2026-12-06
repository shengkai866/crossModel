"""
Text-only reference points for the dual projector (proposal Section 2: "compare against Qwen with
only the question and with the OCR transcript as text").

Frozen Qwen2.5-14B, no projector, no image:
  --mode transcript     : prompt = DeepSeek-OCR2 "Free OCR." transcription of the page + question
  --mode question_only  : prompt = question only

Same val JSONL, same "Question: ...\\nAnswer:" format and same greedy decoding (max 64 new tokens)
as eval_dual_projector.py. One difference, needed for a fair comparison: the projector was
trained to emit EOS after the answer, but plain base Qwen never learned that and keeps writing
("...\\nQuestion: ..."). So generation stops at the first newline after the answer starts; the
uncut text is kept in raw_prediction.

Output rows use the val_predictions.jsonl schema (idx, id, image_path, user_prompt,
target_response, prediction) so docvqa_metrics.py scores them like any projector run.
Resumable: rows already in --out_jsonl are skipped.

  python ocr_to_qwen/baseline_text_qwen.py --mode transcript \\
      --qwen_path Qwen_models/Qwen2.5-14B \\
      --eval_jsonl ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl \\
      --transcripts "ocr_data/spdocvqa_ocr/transcripts_shard*.jsonl" \\
      --qa_json <val_v1.0_withQT.json> --out_jsonl <out>/val_predictions.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from docvqa_metrics import format_table, load_all_answers, score_rows

INSTRUCTION = "Answer the question about the document with a short answer copied from the document where possible.\n\n"


def load_transcripts(patterns: List[str]) -> Dict[str, dict]:
    pages: Dict[str, dict] = {}
    for pattern in patterns:
        paths = sorted(glob.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no transcript files match {pattern!r}")
        for path in paths:
            for line in open(path, encoding="utf-8"):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partial last line from a killed shard
                pages[row["image_path"]] = row
    return pages


def build_prompt(mode: str, user_prompt: str, doc_text: str) -> str:
    # user_prompt is "Question: ...\nAnswer: "; drop the trailing space so the answer's first
    # token carries its own leading space, as base models expect.
    qa = user_prompt.rstrip()
    if mode == "question_only":
        return INSTRUCTION + qa
    return INSTRUCTION + "Document:\n" + doc_text + "\n\n" + qa


@torch.no_grad()
def greedy_answer(model, tok, prompt_ids: torch.Tensor, max_new_tokens: int) -> tuple[str, str]:
    """Greedy decode; returns (answer cut at the first newline, raw text)."""
    out = model(input_ids=prompt_ids, use_cache=True, return_dict=True)
    past = out.past_key_values
    logits = out.logits[0, -1]
    eos = tok.eos_token_id
    gen: List[int] = []
    for _ in range(max_new_tokens):
        nxt = int(logits.argmax().item())
        if eos is not None and nxt == int(eos):
            break
        gen.append(nxt)
        text = tok.decode(gen, skip_special_tokens=True)
        if "\n" in text.lstrip():
            break
        out = model(input_ids=torch.tensor([[nxt]], device=prompt_ids.device), past_key_values=past, use_cache=True, return_dict=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
    raw = tok.decode(gen, skip_special_tokens=True)
    return raw.lstrip().split("\n", 1)[0].strip(), raw


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen text-only baselines on SP-DocVQA val")
    ap.add_argument("--mode", required=True, choices=["transcript", "question_only"])
    ap.add_argument("--qwen_path", required=True)
    ap.add_argument("--eval_jsonl", required=True, help="Projector-format val JSONL (image_path, user_prompt, target_response, id)")
    ap.add_argument("--transcripts", nargs="*", default=[], help="Transcript JSONL files or globs (needed for --mode transcript)")
    ap.add_argument("--qa_json", default=None, help="Official val JSON, for ANLS over all gold answers")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--metrics_path", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--max_doc_tokens", type=int, default=6000, help="Truncate a transcript to this many Qwen tokens")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--print_every", type=int, default=100)
    args = ap.parse_args()

    if args.mode == "transcript" and not args.transcripts:
        ap.error("--mode transcript needs --transcripts")

    samples = [json.loads(l) for l in open(args.eval_jsonl, encoding="utf-8") if l.strip()]
    if args.limit is not None:
        samples = samples[: args.limit]
    pages = load_transcripts(args.transcripts) if args.mode == "transcript" else {}
    if pages:
        have = sum(s["image_path"] in pages for s in samples)
        print(f"[baseline] transcripts for {have}/{len(samples)} questions ({len(pages)} pages loaded)", flush=True)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["idx"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [i for i in range(len(samples)) if i not in done]
    print(f"[baseline] mode={args.mode} n={len(samples)} done={len(done)} todo={len(todo)} out={out_path}", flush=True)

    if todo:
        tok = AutoTokenizer.from_pretrained(args.qwen_path)
        model = AutoModelForCausalLM.from_pretrained(args.qwen_path, torch_dtype=torch.bfloat16).to(args.device)
        model.eval()

        n_missing = n_trunc = 0
        t0 = time.time()
        with open(out_path, "a", encoding="utf-8") as f:
            for k, i in enumerate(todo):
                s = samples[i]
                doc_text, doc_flag = "", None
                if args.mode == "transcript":
                    page = pages.get(s["image_path"])
                    if page is None:
                        n_missing += 1
                        doc_flag = "missing_transcript"
                    else:
                        doc_text = page.get("text", "")
                        ids = tok(doc_text, add_special_tokens=False)["input_ids"]
                        if len(ids) > args.max_doc_tokens:
                            doc_text = tok.decode(ids[: args.max_doc_tokens])
                            n_trunc += 1
                            doc_flag = "truncated"
                        elif page.get("hit_max"):
                            doc_flag = "ocr_hit_max"
                prompt = build_prompt(args.mode, s["user_prompt"], doc_text)
                prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
                row = {
                    "idx": i,
                    "id": s.get("id"),
                    "image_path": s["image_path"],
                    "user_prompt": s["user_prompt"],
                    "target_response": s["target_response"],
                    "prompt_tokens": int(prompt_ids.shape[1]),
                }
                try:
                    row["prediction"], row["raw_prediction"] = greedy_answer(model, tok, prompt_ids, args.max_new_tokens)
                except Exception as exc:  # e.g. OOM on an unusually long page; keep going
                    row["prediction"] = ""
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    torch.cuda.empty_cache()
                if doc_flag:
                    row["doc_flag"] = doc_flag
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if k < 3 or (k + 1) % args.print_every == 0:
                    el = time.time() - t0
                    print(
                        f"[baseline] {k + 1}/{len(todo)} {el / (k + 1):.2f}s/q prompt_tokens={row['prompt_tokens']} "
                        f"gold={s['target_response']!r} pred={row['prediction']!r}",
                        flush=True,
                    )
        print(f"[baseline] finished: missing_transcripts={n_missing} truncated={n_trunc} in {time.time() - t0:.0f}s", flush=True)

    rows = [json.loads(l) for l in open(out_path, encoding="utf-8") if l.strip()]
    n_err = sum("error" in r for r in rows)
    all_answers = load_all_answers(args.qa_json) if args.qa_json else None
    table = format_table({f"qwen_{args.mode}": score_rows(rows, all_answers)})
    if n_err:
        table += f"\n({n_err} samples failed and are excluded; see 'error' in {out_path})"
    print(table, flush=True)
    if args.metrics_path:
        Path(args.metrics_path).write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
