#!/bin/bash
#SBATCH --job-name=ocr2qwen_planb
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=3-00:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=48g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#
# Plan B: teach the visual prefix to "read" before asking it to answer questions.
# Config: full visual prefix, key_source=v, prefill_with_visual, shared trunk (~112M visual params).
#   1) build stage-1 data from DeepSeek-OCR2 transcriptions (sbatch_ocr_transcripts.sh output):
#      page text in <=384-Qwen-token chunks -> ocr_data/spdocvqa_ocr/ocr_pretrain_{train,val}.jsonl
#   2) stage 1: OCR pretraining, frozen Qwen reproduces the page text from the visual prefix
#      -> $RUN_DIR/stage1/final
#   3) stage-1 check on val pages (300 chunks): right image vs swapped image
#      -> ocr_to_qwen/metrics_planb_stage1_<jobid>.txt   (reading works if d_swap is large)
#   4) stage 2: DocVQA training initialised from stage 1 -> $RUN_DIR/stage2/final
#   5) full val eval   -> ocr_to_qwen/metrics_planb_val_<jobid>.txt
#   6) ablation (500)  -> ocr_to_qwen/metrics_planb_ablation_<jobid>.txt
#
# Usage (after the transcription array; the dependency starts it when all shards succeed):
#   sbatch --dependency=afterok:<transcribe_array_jobid> ocr_to_qwen/sbatch_planb_pipeline.sh
#
# Optional env overrides (pass via --export=ALL,KEY=VAL,...):
#   CONFIG   (default: ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_planb.json)
#   RUN_DIR  (default: /scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_planb)
#   EPOCHS1  stage-1 epochs (default: 2)    EPOCHS2  stage-2 epochs (default: 2)
#   SKIP_STAGE1=1  reuse an existing $RUN_DIR/stage1/final
#   INIT_STAGE1    dual_projector.pt to continue stage 1 from (e.g. a previous run's stage1/final)
#   LR1            stage-1 peak learning rate (default: config value)
#   SKIP_CURVE=1   skip step 2b
#   CURVE_EXTRA    space-separated extra checkpoint dirs prepended to the stage-1 d_swap curve
#                  (e.g. the previous run's stage1/checkpoint-*); every $RUN_DIR/stage1/checkpoint-*
#                  and stage1/final are always on it -> ocr_to_qwen/metrics_planb_stage1_curve_<jobid>.txt

set -euo pipefail
# Name the failing line instead of exiting silently (job 27892639 died between steps with no message).
trap 'echo "[planb] ERROR: line $LINENO exited with status $?" >&2' ERR

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=${CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_planb.json}
RUN_DIR=${RUN_DIR:-/scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_planb}
EPOCHS1=${EPOCHS1:-2}
EPOCHS2=${EPOCHS2:-2}
OCR_DIR=ocr_data/spdocvqa_ocr
QA_DIR=ocr_data/spdocvqa_qas
MDIR="$ROOT/ocr_to_qwen"
mkdir -p "$RUN_DIR/stage1" "$RUN_DIR/stage2"

module load python/3.10
source deepseek_ocr/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

QWEN_PATH=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['model']['base_model'])" "$CONFIG")
echo "[planb] job=${SLURM_JOB_ID} node=$(hostname) config=$CONFIG run_dir=$RUN_DIR epochs1=$EPOCHS1 epochs2=$EPOCHS2"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

GPU_LOG="$RUN_DIR/gpu_mem-${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 60 > "$GPU_LOG" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

# ---------------- 1) stage-1 data ----------------
echo "[planb] ===== step 1/6: build OCR pretraining data ====="
for SPLIT in train val; do
  python ocr_to_qwen/build_ocr_pretrain_jsonl.py \
    --transcripts "$OCR_DIR/transcripts_shard*.jsonl" \
    --images_from "$QA_DIR/spdocvqa_${SPLIT}.projector.jsonl" \
    --qwen_tokenizer "$QWEN_PATH" \
    --out_jsonl "$OCR_DIR/ocr_pretrain_${SPLIT}.jsonl"
done

# ---------------- 2) stage 1: OCR pretraining ----------------
if [[ "${SKIP_STAGE1:-0}" != "1" ]]; then
  echo "[planb] ===== step 2/6: stage-1 OCR pretraining ====="
  STAGE1_ARGS=()
  [[ -n "${INIT_STAGE1:-}" ]] && STAGE1_ARGS+=(--init_checkpoint "$INIT_STAGE1")
  [[ -n "${LR1:-}" ]] && STAGE1_ARGS+=(--learning_rate "$LR1")
  python ocr_to_qwen/train_dual_projector.py \
    --config "$CONFIG" \
    --train_jsonl "$OCR_DIR/ocr_pretrain_train.jsonl" \
    --output_dir "$RUN_DIR/stage1" \
    --num_epochs "$EPOCHS1" \
    "${STAGE1_ARGS[@]}"
fi

# ---------------- 2b) stage-1 learning curve: d_swap at every saved checkpoint ----------------
# Same 300 val chunks each time; loss is teacher-forced, so a short generation is enough.
if [[ "${SKIP_CURVE:-0}" != "1" ]]; then
echo "[planb] ===== step 2b: stage-1 d_swap curve ====="
CURVE_DIRS=(${CURVE_EXTRA:-})
while IFS= read -r d; do CURVE_DIRS+=("$d"); done < <(ls -d "$RUN_DIR"/stage1/checkpoint-* 2>/dev/null | sort -V)
CURVE_DIRS+=("$RUN_DIR/stage1/final")
CURVE_OUT="$RUN_DIR/stage1/curve_${SLURM_JOB_ID}"
CURVE_ROWS=()
for i in "${!CURVE_DIRS[@]}"; do
  CK="${CURVE_DIRS[$i]}"
  LABEL="$(printf '%02d' "$i")_$(basename "$(dirname "$CK")")_$(basename "$CK")"
  CONFIG="$CONFIG" CHECKPOINT_DIR="$CK" EVAL_JSONL="$OCR_DIR/ocr_pretrain_val.jsonl" \
  EVAL_LIMIT=300 ABLATIONS="none:swap_image" MAX_NEW_TOKENS=16 OUT_DIR="$CURVE_OUT/$LABEL" \
    bash ocr_to_qwen/sbatch_eval_dual_projector.sh > "$CURVE_OUT.$LABEL.log" 2>&1 \
    || echo "[planb] WARNING: curve eval failed for $CK" >&2
  CURVE_ROWS+=("$LABEL=$CK")
done
python - "$CURVE_OUT" "${CURVE_ROWS[@]}" <<'EOF' | tee "$MDIR/metrics_planb_stage1_curve_${SLURM_JOB_ID}.txt" || echo "[planb] WARNING: curve summary failed" >&2
import json, os, sys
out = sys.argv[1]
print(f"{'checkpoint':70s} {'loss':>7s} {'swap':>7s} {'d_swap':>7s}")
for item in sys.argv[2:]:
    label, ck = item.split("=", 1)
    try:
        a = {r["idx"]: r["loss"] for r in map(json.loads, open(os.path.join(out, label, "none", "val_predictions.jsonl")))}
        b = {r["idx"]: r["loss"] for r in map(json.loads, open(os.path.join(out, label, "swap_image", "val_predictions.jsonl")))}
    except FileNotFoundError:
        print(f"{ck:70s}   (missing)")
        continue
    ks = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    la, lb = sum(a[k] for k in ks) / len(ks), sum(b[k] for k in ks) / len(ks)
    print(f"{ck[-70:]:70s} {la:7.4f} {lb:7.4f} {lb - la:+7.4f}")
EOF
fi

# ---------------- 3) stage-1 check: does the prefix let Qwen read the page? ----------------
echo "[planb] ===== step 3/6: stage-1 check on val pages ====="
CONFIG="$CONFIG" CHECKPOINT_DIR="$RUN_DIR/stage1/final" EVAL_JSONL="$OCR_DIR/ocr_pretrain_val.jsonl" \
EVAL_LIMIT=300 ABLATIONS="none:swap_image" MAX_NEW_TOKENS=96 \
OUT_DIR="$RUN_DIR/stage1/eval_val_pages_${SLURM_JOB_ID}" \
METRICS_PATH="$MDIR/metrics_planb_stage1_${SLURM_JOB_ID}.txt" \
  bash ocr_to_qwen/sbatch_eval_dual_projector.sh

# ---------------- 4) stage 2: DocVQA from the stage-1 projector ----------------
echo "[planb] ===== step 4/6: stage-2 DocVQA training ====="
python ocr_to_qwen/train_dual_projector.py \
  --config "$CONFIG" \
  --train_jsonl "$QA_DIR/spdocvqa_train.projector.jsonl" \
  --output_dir "$RUN_DIR/stage2" \
  --num_epochs "$EPOCHS2" \
  --init_checkpoint "$RUN_DIR/stage1/final/dual_projector.pt"

# ---------------- 5) full val eval ----------------
echo "[planb] ===== step 5/6: full val eval ====="
CONFIG="$CONFIG" CHECKPOINT_DIR="$RUN_DIR/stage2/final" \
OUT_DIR="$RUN_DIR/stage2/eval_val_${SLURM_JOB_ID}" \
METRICS_PATH="$MDIR/metrics_planb_val_${SLURM_JOB_ID}.txt" \
  bash ocr_to_qwen/sbatch_eval_dual_projector.sh

# ---------------- 6) ablation ----------------
echo "[planb] ===== step 6/6: ablation (500 val) ====="
CONFIG="$CONFIG" CHECKPOINT_DIR="$RUN_DIR/stage2/final" \
EVAL_LIMIT=500 ABLATIONS="none:swap_image:no_visual:no_text" \
OUT_DIR="$RUN_DIR/stage2/eval_ablation_${SLURM_JOB_ID}" \
METRICS_PATH="$MDIR/metrics_planb_ablation_${SLURM_JOB_ID}.txt" \
  bash ocr_to_qwen/sbatch_eval_dual_projector.sh

echo "[planb] done."
echo "[planb]   stage-1 check : $MDIR/metrics_planb_stage1_${SLURM_JOB_ID}.txt"
echo "[planb]   stage-1 curve : $MDIR/metrics_planb_stage1_curve_${SLURM_JOB_ID}.txt"
echo "[planb]   val           : $MDIR/metrics_planb_val_${SLURM_JOB_ID}.txt"
echo "[planb]   ablation      : $MDIR/metrics_planb_ablation_${SLURM_JOB_ID}.txt"
echo "[planb]   checkpoints   : $RUN_DIR"
