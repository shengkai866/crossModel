#!/bin/bash
#SBATCH --job-name=ocr2qwen_dual
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=6-0:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=150g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#
# Train the DeepSeek-OCR2 -> Qwen2.5-14B dual projector, then evaluate the final
# checkpoint on the val set (teacher-forcing loss + greedy predictions).
#
# Everything is written under RUN_DIR (default: /scratch/.../shengkai/deepseek_to_qwen):
#   $RUN_DIR/checkpoint-*/, $RUN_DIR/final/dual_projector.pt   trained projector
#   $RUN_DIR/eval/val_predictions.jsonl, $RUN_DIR/eval/eval.log   eval results
#
# Usage (from anywhere):
#   sbatch ocr_to_qwen/sbatch_train_dual_projector.sh                                 # full run on 2x L40S
#   sbatch --partition=drjieliu-h100 ocr_to_qwen/sbatch_train_dual_projector.sh       # full run on 2x H100
#   sbatch --export=ALL,MAX_SAMPLES=2000 --time=12:00:00 ocr_to_qwen/sbatch_train_dual_projector.sh   # smoke test
#
# Optional env overrides (pass via --export=ALL,KEY=VAL,...):
#   CONFIG       config json            (default: ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json)
#   TRAIN_JSONL  training jsonl         (default: ocr_data/spdocvqa_qas/spdocvqa_train.projector.jsonl)
#   MAX_SAMPLES  use only the first N lines of TRAIN_JSONL (smoke test)
#   RUN_DIR      output root            (default: /scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen;
#                                        smoke tests use $RUN_DIR/smoke_<jobid>)
#   EVAL_JSONL   eval jsonl             (default: ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl)
#   EVAL_LIMIT   eval only first N val samples (default: all; 200 for smoke tests)
#   SKIP_EVAL=1  train only

set -euo pipefail

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=${CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json}
TRAIN_JSONL=${TRAIN_JSONL:-ocr_data/spdocvqa_qas/spdocvqa_train.projector.jsonl}
EVAL_JSONL=${EVAL_JSONL:-ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl}
RUN_DIR=${RUN_DIR:-/scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen}
LOG_DIR="$ROOT/ocr_to_qwen/logs"
mkdir -p "$LOG_DIR"

module load python/3.10
source deepseek_ocr/bin/activate
export HF_DATASETS_CACHE=/scratch/drjieliu_root/drjieliu/shengkai/hf_datasets_cache
# Reduce CUDA memory fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# Smoke test: truncate the training set and write checkpoints to a separate dir.
if [[ -n "${MAX_SAMPLES:-}" ]]; then
  SUBSET="$LOG_DIR/train_subset_${SLURM_JOB_ID}.jsonl"
  head -n "$MAX_SAMPLES" "$TRAIN_JSONL" > "$SUBSET"
  TRAIN_JSONL="$SUBSET"
  RUN_DIR="$RUN_DIR/smoke_${SLURM_JOB_ID}"
  EVAL_LIMIT=${EVAL_LIMIT:-200}
fi
EVAL_DIR="$RUN_DIR/eval"
mkdir -p "$RUN_DIR" "$EVAL_DIR"

EVAL_LIMIT_ARGS=()
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  EVAL_LIMIT_ARGS+=(--limit "$EVAL_LIMIT")
fi

echo "[sbatch] job=${SLURM_JOB_ID} node=$(hostname) partition=${SLURM_JOB_PARTITION}"
echo "[sbatch] config=$CONFIG"
echo "[sbatch] train_jsonl=$TRAIN_JSONL ($(wc -l < "$TRAIN_JSONL") samples)"
echo "[sbatch] run_dir=$RUN_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# Log per-GPU memory every 60s to check the memory estimate (cuda:0 = Qwen, cuda:1 = teacher + projector).
GPU_LOG="$LOG_DIR/gpu_mem-${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 60 > "$GPU_LOG" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

# ---------------- train ----------------
echo "[sbatch] ===== train ====="
python ocr_to_qwen/train_dual_projector.py \
  --config "$CONFIG" \
  --train_jsonl "$TRAIN_JSONL" \
  --output_dir "$RUN_DIR"

# ---------------- eval with the trained projector ----------------
if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo "[sbatch] SKIP_EVAL=1, done. gpu memory log: $GPU_LOG"
  exit 0
fi
if [[ ! -f "$RUN_DIR/final/dual_projector.pt" ]]; then
  echo "[sbatch] ERROR: $RUN_DIR/final/dual_projector.pt not found, skipping eval" >&2
  exit 1
fi

echo "[sbatch] ===== eval: $RUN_DIR/final on $EVAL_JSONL (limit=${EVAL_LIMIT:-all}) ====="
python ocr_to_qwen/eval_dual_projector.py \
  --config "$CONFIG" \
  --checkpoint_dir "$RUN_DIR/final" \
  --eval_jsonl "$EVAL_JSONL" \
  --print_every 50 \
  --out_jsonl "$EVAL_DIR/val_predictions.jsonl" \
  "${EVAL_LIMIT_ARGS[@]}" 2>&1 | tee "$EVAL_DIR/eval.log"

echo "[sbatch] done."
echo "[sbatch]   checkpoints : $RUN_DIR"
echo "[sbatch]   eval results: $EVAL_DIR/val_predictions.jsonl"
echo "[sbatch]   gpu mem log : $GPU_LOG"
