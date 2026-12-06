"""
DocVQA scoring shared by the text baselines and for re-scoring existing projector predictions.

Two flavours of every metric:
  *_first : against the first gold answer only (what every number in EXPERIMENTS.md uses)
  *_all   : best match over all gold answers (official DocVQA ANLS convention)

Normalisation, Levenshtein and ANLS (tau = 0.5) are identical to the metrics block in
sbatch_eval_dual_projector.sh, so *_first numbers are directly comparable to earlier runs.

Re-score prediction files (any val_predictions.jsonl from eval_dual_projector.py or
baseline_text_qwen.py) with all gold answers:

  python ocr_to_qwen/docvqa_metrics.py --qa_json <val_v1.0_withQT.json> \
      --pred name1=path/to/val_predictions.jsonl name2=path/to/other.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from typing import Dict, Iterable, List, Optional


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def anls(p: str, g: str, tau: float = 0.5) -> float:
    p, g = norm(p), norm(g)
    if not p and not g:
        return 1.0
    nl = lev(p, g) / max(len(p), len(g))
    return 1.0 - nl if nl < tau else 0.0


def load_all_answers(qa_json: str) -> Dict[str, List[str]]:
    """questionId (as str) -> list of gold answers, from the official SP-DocVQA val JSON."""
    obj = json.load(open(qa_json, encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for item in obj["data"]:
        answers = item.get("answers")
        if item.get("questionId") is None or not answers:
            continue
        if isinstance(answers, str):
            answers = [answers]
        out[str(item["questionId"])] = [str(a).strip() for a in answers]
    return out


def score_rows(rows: Iterable[dict], all_answers: Optional[Dict[str, List[str]]] = None) -> Dict[str, float]:
    """rows: dicts with prediction, target_response and (for *_all) id."""
    rows = [r for r in rows if "error" not in r]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    res = {
        "n": n,
        "EM_first": sum(norm(r["prediction"]) == norm(r["target_response"]) for r in rows) / n,
        "contains_first": sum(norm(r["target_response"]) in norm(r["prediction"]) for r in rows) / n,
        "ANLS_first": sum(anls(r["prediction"], r["target_response"]) for r in rows) / n,
    }
    if all_answers is not None:
        missing = 0
        em = cont = a = 0.0
        for r in rows:
            golds = all_answers.get(str(r.get("id")))
            if not golds:
                missing += 1
                golds = [r["target_response"]]
            p = norm(r["prediction"])
            em += any(p == norm(g) for g in golds)
            cont += any(norm(g) in p for g in golds)
            a += max(anls(r["prediction"], g) for g in golds)
        res.update({"EM_all": em / n, "contains_all": cont / n, "ANLS_all": a / n, "missing_ids": missing})
    return res


def format_table(results: Dict[str, Dict[str, float]]) -> str:
    cols = ["n", "EM_first", "contains_first", "ANLS_first", "EM_all", "contains_all", "ANLS_all"]
    lines = [f"{'run':28s} " + " ".join(f"{c:>14s}" for c in cols)]
    for name, r in results.items():
        cells = []
        for c in cols:
            v = r.get(c)
            cells.append(f"{'-':>14s}" if v is None else (f"{v:14d}" if c == "n" else f"{v:14.4f}"))
        lines.append(f"{name:28s} " + " ".join(cells))
    miss = {k: r.get("missing_ids") for k, r in results.items() if r.get("missing_ids")}
    if miss:
        lines.append(f"(ids not found in qa_json, scored against first answer only: {miss})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-score DocVQA prediction JSONL files (first answer and all answers)")
    ap.add_argument("--qa_json", default=None, help="Official val JSON with all answers (val_v1.0*.json)")
    ap.add_argument("--pred", nargs="+", required=True, help="name=path pairs (or bare paths)")
    ap.add_argument("--out", default=None, help="Also write the table to this file")
    args = ap.parse_args()

    all_answers = load_all_answers(args.qa_json) if args.qa_json else None
    results = {}
    for item in args.pred:
        name, path = item.split("=", 1) if "=" in item else (item, item)
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        results[name] = score_rows(rows, all_answers)
    table = format_table(results)
    print(table)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
