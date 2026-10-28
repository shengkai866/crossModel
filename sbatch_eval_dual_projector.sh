#!/bin/bash
#SBATCH --job-name=ocr2qwen_eval
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=2
#SBATCH --time=4:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=50g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=END,FAIL
#
# Eval-only: run a trained DeepSeek-OCR2 -> Qwen2.5-14B dual projector checkpoint on the
# val set (teacher-forcing loss + greedy predictions), then print EM / ANLS.
# Full val (5349 samples) takes ~70 min on 2x L40S.
#
# Usage (from anywhere):
#   sbatch ocr_to_qwen/sbatch_eval_dual_projector.sh                                  # full val, final ckpt
#   sbatch --export=ALL,EVAL_LIMIT=500 --time=1:00:00 ocr_to_qwen/sbatch_eval_dual_projector.sh   # quick check
#   sbatch --export=ALL,CHECKPOINT_DIR=/scratch/.../deepseek_to_qwen/checkpoint-5000 ocr_to_qwen/sbatch_eval_dual_projector.sh
#   # Does the model use the image? ~500 samples x 5 settings, ~40 min:
#   sbatch --export=ALL,EVAL_LIMIT=500,ABLATIONS=none:swap_image:no_visual:no_text:prompt_only ocr_to_qwen/sbatch_eval_dual_projector.sh
#
# Optional env overrides (pass via --export=ALL,KEY=VAL,...):
#   CONFIG          config json     (default: ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json)
#   RUN_DIR         training output root (default: /scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen)
#   CHECKPOINT_DIR  dir containing dual_projector.pt (default: $RUN_DIR/final)
#   EVAL_JSONL      eval jsonl      (default: ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl)
#   EVAL_LIMIT      eval only first N samples (default: all)
#   OUT_DIR         where to write results (default: $RUN_DIR/eval_<ckpt name>_<jobid>)
#   MAX_NEW_TOKENS  greedy max new tokens (default: 64; DocVQA answers are short)
#   ABLATIONS       ':'-separated list (sbatch --export splits on ','): none, swap_image, no_visual, no_text, prompt_only (default: none)
#                   swap_image = teacher sees another sample's image; prompt_only = plain Qwen.
#                   With >1 ablation each gets $OUT_DIR/<ablation>/, compared in metrics.txt.
#   METRICS_PATH    also write metrics.txt to this path (optional; always written to $OUT_DIR/metrics.txt)

set -euo pipefail

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=${CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json}
RUN_DIR=${RUN_DIR:-/scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-$RUN_DIR/final}
EVAL_JSONL=${EVAL_JSONL:-ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
ABLATIONS=${ABLATIONS:-none}
OUT_DIR=${OUT_DIR:-$RUN_DIR/eval_$(basename "$CHECKPOINT_DIR")_${SLURM_JOB_ID}}
mkdir -p "$OUT_DIR"

module load python/3.10
source deepseek_ocr/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

if [[ ! -f "$CHECKPOINT_DIR/dual_projector.pt" ]]; then
  echo "[sbatch] ERROR: $CHECKPOINT_DIR/dual_projector.pt not found" >&2
  exit 1
fi

EVAL_LIMIT_ARGS=()
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  EVAL_LIMIT_ARGS+=(--limit "$EVAL_LIMIT")
fi

echo "[sbatch] job=${SLURM_JOB_ID} node=$(hostname) partition=${SLURM_JOB_PARTITION}"
echo "[sbatch] config=$CONFIG"
echo "[sbatch] checkpoint=$CHECKPOINT_DIR"
echo "[sbatch] eval_jsonl=$EVAL_JSONL (limit=${EVAL_LIMIT:-all}) max_new_tokens=$MAX_NEW_TOKENS"
echo "[sbatch] ablations=$ABLATIONS"
echo "[sbatch] out_dir=$OUT_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

IFS=':,' read -r -a ABLATION_LIST <<< "$ABLATIONS"
for ABL in "${ABLATION_LIST[@]}"; do
  # Single "none" run keeps the old flat layout; multiple runs get one subdir each.
  if [[ "${#ABLATION_LIST[@]}" -eq 1 && "$ABL" == "none" ]]; then
    ABL_DIR="$OUT_DIR"
  else
    ABL_DIR="$OUT_DIR/$ABL"
  fi
  mkdir -p "$ABL_DIR"
  echo "[sbatch] ===== eval ablation=$ABL -> $ABL_DIR ====="
  python ocr_to_qwen/eval_dual_projector.py \
    --config "$CONFIG" \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --eval_jsonl "$EVAL_JSONL" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --ablation "$ABL" \
    --print_every 50 \
    --out_jsonl "$ABL_DIR/val_predictions.jsonl" \
    "${EVAL_LIMIT_ARGS[@]}" 2>&1 | grep -v -E '^(BASE|PATCHES): |^=+$' | tee "$ABL_DIR/eval.log"
done

# ---------------- metrics: EM / contains / ANLS (DocVQA-style, case-insensitive) ----------------
# One row per ablation. d_loss = mean per-sample loss change vs "none" on the same samples:
# if swap_image / no_visual give d_loss ~ 0, the model is not using the image.
echo "[sbatch] ===== metrics ====="
python - "$OUT_DIR" "${ABLATION_LIST[@]}" <<'EOF' | tee "$OUT_DIR/metrics.txt" ${METRICS_PATH:+"$METRICS_PATH"}
import json, os, re, sys, collections

def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())

def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]

def anls(p, g, tau=0.5):
    p, g = norm(p), norm(g)
    if not p and not g:
        return 1.0
    nl = lev(p, g) / max(len(p), len(g))
    return 1.0 - nl if nl < tau else 0.0

out_dir, abls = sys.argv[1], sys.argv[2:]
flat = len(abls) == 1 and abls[0] == "none"
runs = {}
for abl in abls:
    path = os.path.join(out_dir, "val_predictions.jsonl") if flat else os.path.join(out_dir, abl, "val_predictions.jsonl")
    runs[abl] = [r for r in map(json.loads, open(path)) if "error" not in r]

ref = {r["idx"]: r["loss"] for r in runs.get("none", []) if r["loss"] is not None}
print(f"{'ablation':12s} {'n':>5s} {'EM':>7s} {'contains':>8s} {'ANLS':>7s} {'loss':>7s} {'d_loss':>7s}")
for abl, rows in runs.items():
    n = len(rows)
    em = sum(norm(r["prediction"]) == norm(r["target_response"]) for r in rows) / n
    contains = sum(norm(r["target_response"]) in norm(r["prediction"]) for r in rows) / n
    a = sum(anls(r["prediction"], r["target_response"]) for r in rows) / n
    losses = [r["loss"] for r in rows if r["loss"] is not None]
    paired = [r["loss"] - ref[r["idx"]] for r in rows if r["loss"] is not None and r["idx"] in ref]
    d = f"{sum(paired)/len(paired):+.4f}" if paired and abl != "none" else "-"
    print(f"{abl:12s} {n:5d} {em:7.4f} {contains:8.4f} {a:7.4f} {sum(losses)/len(losses):7.4f} {d:>7s}")
for abl, rows in runs.items():
    print(f"top-10 predictions [{abl}]:", collections.Counter(norm(r["prediction"]) for r in rows).most_common(10))
EOF

echo "[sbatch] done."
echo "[sbatch]   results: $OUT_DIR"
echo "[sbatch]   metrics: $OUT_DIR/metrics.txt ${METRICS_PATH:-}"
