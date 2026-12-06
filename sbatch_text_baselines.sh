#!/bin/bash
#SBATCH --job-name=ocr2qwen_text_baselines
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=10:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=64g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#
# Text-only reference points for the dual projector, on the full SP-DocVQA val set (5,349 q):
#   1) Qwen2.5-14B + DeepSeek-OCR2 transcript of the page + question   (proposal's OCR-transcript baseline)
#   2) Qwen2.5-14B + question only                                     (question-only baseline)
#   3) Re-score existing projector prediction files against ALL gold answers (official-style ANLS)
# One GPU (Qwen only; no DeepSeek-OCR2, no projector). Resumable: resubmit and finished rows are kept.
#
#   sbatch ocr_to_qwen/sbatch_text_baselines.sh
#   sbatch --export=ALL,EVAL_LIMIT=50 --time=0:30:00 ocr_to_qwen/sbatch_text_baselines.sh   # smoke test
#
# Optional env overrides (--export=ALL,KEY=VAL,...):
#   QA_JSON     official val JSON with all answers (default: first val_v1.0*.json found under ROOT/..)
#   OUT_DIR     default: ocr_to_qwen/results/text_baselines
#   MODES       ':'-separated, default transcript:question_only
#   EVAL_LIMIT  first N questions only
#   PRED_ROOT   where old projector eval dirs live (default: /scratch/drjieliu_root/drjieliu/shengkai)

set -euo pipefail
trap 'echo "[baselines] ERROR: line $LINENO exited with status $?" >&2' ERR

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_planb.json
EVAL_JSONL=ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl
TRANSCRIPTS="ocr_data/spdocvqa_ocr/transcripts_shard*.jsonl"
OUT_DIR=${OUT_DIR:-ocr_to_qwen/results/text_baselines}
MODES=${MODES:-transcript:question_only}
PRED_ROOT=${PRED_ROOT:-/scratch/drjieliu_root/drjieliu/shengkai}
TAG=${EVAL_LIMIT:+limit${EVAL_LIMIT}_}${SLURM_JOB_ID:-local}
mkdir -p "$OUT_DIR" ocr_to_qwen/logs

module load python/3.10
source deepseek_ocr/bin/activate
export PYTHONUNBUFFERED=1

QWEN_PATH=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['model']['base_model'])" "$CONFIG")
if [[ -z "${QA_JSON:-}" ]]; then
  QA_JSON=$(find "$ROOT/.." -maxdepth 6 -name 'val_v1.0*.json' 2>/dev/null | head -1 || true)
fi
QA_ARGS=()
if [[ -n "${QA_JSON:-}" && -f "$QA_JSON" ]]; then
  QA_ARGS=(--qa_json "$QA_JSON")
else
  echo "[baselines] WARNING: no val_v1.0*.json found; scoring against the first answer only (set QA_JSON)" >&2
fi
LIMIT_ARGS=()
[[ -n "${EVAL_LIMIT:-}" ]] && LIMIT_ARGS=(--limit "$EVAL_LIMIT")

echo "[baselines] job=${SLURM_JOB_ID:-} node=$(hostname) qwen=$QWEN_PATH qa_json=${QA_JSON:-none} limit=${EVAL_LIMIT:-all}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true

IFS=':,' read -r -a MODE_LIST <<< "$MODES"
for MODE in "${MODE_LIST[@]}"; do
  echo "[baselines] ===== mode=$MODE ====="
  OUT="$OUT_DIR/${MODE}${EVAL_LIMIT:+_limit$EVAL_LIMIT}"
  python ocr_to_qwen/baseline_text_qwen.py \
    --mode "$MODE" \
    --qwen_path "$QWEN_PATH" \
    --eval_jsonl "$EVAL_JSONL" \
    --transcripts "$TRANSCRIPTS" \
    --out_jsonl "$OUT/val_predictions.jsonl" \
    --metrics_path "$OUT/metrics.txt" \
    "${QA_ARGS[@]}" "${LIMIT_ARGS[@]}"
done

# ---------------- 3) one table: baselines + every projector run still on disk ----------------
# Full-val prediction files from EXPERIMENTS.md (job IDs). Missing ones (scratch purge) are skipped.
echo "[baselines] ===== combined table ====="
PRED_ARGS=()
for MODE in "${MODE_LIST[@]}"; do
  P="$OUT_DIR/${MODE}${EVAL_LIMIT:+_limit$EVAL_LIMIT}/val_predictions.jsonl"
  [[ -f "$P" ]] && PRED_ARGS+=("qwen_${MODE}=$P")
done
if [[ -z "${EVAL_LIMIT:-}" ]]; then
  for PAIR in pooled_27798715:27798715 fullvis_27801205:27801205 planb_27826833:27826833 planb_long_27904876:27904876; do
    NAME=${PAIR%%:*}; JOB=${PAIR##*:}
    # Full-val evals are written flat to .../eval_*_<jobid>/val_predictions.jsonl; overfit, stage-1
    # and ablation evals sit one level deeper (<ablation>/val_predictions.jsonl) and don't match.
    P=$(find "$PRED_ROOT" -maxdepth 5 -path "*/eval_*${JOB}/val_predictions.jsonl" 2>/dev/null | head -1 || true)
    if [[ -n "$P" ]]; then PRED_ARGS+=("$NAME=$P"); echo "[baselines] found $NAME: $P"
    else echo "[baselines] not found (purged or other path): $NAME"; fi
  done
fi
python ocr_to_qwen/docvqa_metrics.py "${QA_ARGS[@]}" --pred "${PRED_ARGS[@]}" \
  --out "ocr_to_qwen/metrics_text_baselines_${TAG}.txt"

echo "[baselines] done -> ocr_to_qwen/metrics_text_baselines_${TAG}.txt"
