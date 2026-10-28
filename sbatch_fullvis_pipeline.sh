#!/bin/bash
#SBATCH --job-name=ocr2qwen_fullvis_pipe
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=3-00:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=150g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#
# One job, four steps, for the full-visual (no resampler) dual projector:
#   1) ambiguous overfit test (~2 h): 16 questions x 16 samples whose answers only the image
#      can determine; eval none vs swap_image on that subset
#      -> ocr_to_qwen/metrics_overfit_<jobid>.txt
#   2) full training on spdocvqa train (~27 h, 3 epochs, per-epoch shuffle)
#      -> $RUN_DIR/checkpoint-*/, $RUN_DIR/final/
#   3) full val eval of $RUN_DIR/final (~70 min)
#      -> ocr_to_qwen/metrics_fullvis_val_<jobid>.txt
#   4) ablation on the first 500 val samples: none / swap_image / no_visual / no_text (~40 min)
#      -> ocr_to_qwen/metrics_fullvis_ablation_<jobid>.txt
# Step 1 failing does not stop training; steps 2-4 stop the job on failure.
#
# Usage (from anywhere):
#   sbatch ocr_to_qwen/sbatch_fullvis_pipeline.sh
#   sbatch --export=ALL,SKIP_OVERFIT=1 ocr_to_qwen/sbatch_fullvis_pipeline.sh     # steps 2-4 only
#
# Optional env overrides (pass via --export=ALL,KEY=VAL,...):
#   CONFIG        (default: ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json)
#   RUN_DIR       training output (default: /scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_fullvis)
#   SKIP_OVERFIT  1 = skip step 1
#   ABLATION_LIMIT  val samples for step 4 (default: 500)

set -euo pipefail

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=${CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json}
RUN_DIR=${RUN_DIR:-/scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_fullvis}
ABLATION_LIMIT=${ABLATION_LIMIT:-500}
MDIR="$ROOT/ocr_to_qwen"

echo "[pipeline] job=${SLURM_JOB_ID} node=$(hostname) config=$CONFIG run_dir=$RUN_DIR"

# ---------------- 1) ambiguous overfit test ----------------
if [[ "${SKIP_OVERFIT:-0}" != "1" ]]; then
  echo "[pipeline] ===== step 1/4: ambiguous overfit test ====="
  if CONFIG="$CONFIG" SUBSET_MODE=ambiguous METRICS_PATH="$MDIR/metrics_overfit_${SLURM_JOB_ID}.txt" \
      bash ocr_to_qwen/sbatch_overfit_dual_projector.sh; then
    echo "[pipeline] step 1 metrics:"
    cat "$MDIR/metrics_overfit_${SLURM_JOB_ID}.txt"
  else
    echo "[pipeline] WARNING: step 1 (overfit test) failed; continuing with training" >&2
  fi
fi

# ---------------- 2) full training (its built-in eval is skipped; steps 3-4 replace it) ----------------
echo "[pipeline] ===== step 2/4: full training ====="
CONFIG="$CONFIG" RUN_DIR="$RUN_DIR" SKIP_EVAL=1 \
  bash ocr_to_qwen/sbatch_train_dual_projector.sh

# ---------------- 3) full val eval ----------------
echo "[pipeline] ===== step 3/4: full val eval ====="
CONFIG="$CONFIG" RUN_DIR="$RUN_DIR" CHECKPOINT_DIR="$RUN_DIR/final" \
OUT_DIR="$RUN_DIR/eval_final_val_${SLURM_JOB_ID}" \
METRICS_PATH="$MDIR/metrics_fullvis_val_${SLURM_JOB_ID}.txt" \
  bash ocr_to_qwen/sbatch_eval_dual_projector.sh

# ---------------- 4) ablation on the first ABLATION_LIMIT val samples ----------------
echo "[pipeline] ===== step 4/4: ablation ====="
CONFIG="$CONFIG" RUN_DIR="$RUN_DIR" CHECKPOINT_DIR="$RUN_DIR/final" \
EVAL_LIMIT="$ABLATION_LIMIT" ABLATIONS="none:swap_image:no_visual:no_text" \
OUT_DIR="$RUN_DIR/eval_final_ablation_${SLURM_JOB_ID}" \
METRICS_PATH="$MDIR/metrics_fullvis_ablation_${SLURM_JOB_ID}.txt" \
  bash ocr_to_qwen/sbatch_eval_dual_projector.sh

echo "[pipeline] done."
echo "[pipeline]   overfit  : $MDIR/metrics_overfit_${SLURM_JOB_ID}.txt"
echo "[pipeline]   val      : $MDIR/metrics_fullvis_val_${SLURM_JOB_ID}.txt"
echo "[pipeline]   ablation : $MDIR/metrics_fullvis_ablation_${SLURM_JOB_ID}.txt"
echo "[pipeline]   ckpts    : $RUN_DIR"
