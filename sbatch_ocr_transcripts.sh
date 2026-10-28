#!/bin/bash
#SBATCH --job-name=ocr2qwen_transcribe
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=8:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=32g
#SBATCH --array=0-7
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%A_%a.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=END,FAIL
#
# DeepSeek-OCR2 "Free OCR." transcriptions of every unique train + val image (11480 pages),
# split over the array tasks (one GPU each). ~6 s/page -> ~2.5 h per task with 8 tasks.
# Resumable: re-running a task skips pages already in its shard file.
#
#   sbatch ocr_to_qwen/sbatch_ocr_transcripts.sh
#
# Output: ocr_data/spdocvqa_ocr/transcripts_shard<k>.jsonl  (image_path, text, n_tokens, hit_max)

set -euo pipefail

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=${CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_planb.json}
OUT_DIR=${OUT_DIR:-ocr_data/spdocvqa_ocr}
NUM_SHARDS=${SLURM_ARRAY_TASK_COUNT:-8}
SHARD_ID=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$OUT_DIR"

module load python/3.10
source deepseek_ocr/bin/activate
export PYTHONUNBUFFERED=1

echo "[transcribe] job=${SLURM_ARRAY_JOB_ID:-}_${SHARD_ID} node=$(hostname) shard=$SHARD_ID/$NUM_SHARDS"
python ocr_to_qwen/generate_ocr_transcripts.py \
  --config "$CONFIG" \
  --jsonl ocr_data/spdocvqa_qas/spdocvqa_train.projector.jsonl ocr_data/spdocvqa_qas/spdocvqa_val.projector.jsonl \
  --out_jsonl "$OUT_DIR/transcripts_shard${SHARD_ID}.jsonl" \
  --num_shards "$NUM_SHARDS" \
  --shard_id "$SHARD_ID" 2>&1 | grep --line-buffered -v -E '^(BASE|PATCHES): |^=+$|^torch\.Size'
