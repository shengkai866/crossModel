#!/bin/bash
#SBATCH --job-name=ocr2qwen_overfit
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=8:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=150g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=END,FAIL
#
# Overfit sanity check before a full run: train the dual projector on a small random subset
# of the training set for many epochs, then eval on THAT SAME subset with and without the
# right image. If the pipeline can carry image content, train loss should approach 0,
# EM/ANLS on the subset should be high, and swap_image should be much worse than none.
# ~2 h on 2x L40S for the defaults (256 samples x 30 epochs + eval).
#
# Usage (from anywhere):
#   sbatch ocr_to_qwen/sbatch_overfit_dual_projector.sh                  # full-visual config (default)
#   sbatch --export=ALL,SUBSET_MODE=ambiguous ocr_to_qwen/sbatch_overfit_dual_projector.sh   # image-necessary subset
#   sbatch --export=ALL,CONFIG=ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector.json \
#     ocr_to_qwen/sbatch_overfit_dual_projector.sh                       # same test on the old resample config
#
# Optional env overrides (pass via --export=ALL,KEY=VAL,...):
#   CONFIG       config json   (default: ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json)
#   TRAIN_JSONL  full training jsonl to sample from (default: ocr_data/spdocvqa_qas/spdocvqa_train.projector.jsonl)
#   N_SAMPLES    subset size (default: 256)
#   SUBSET_MODE  random    : fixed-seed random lines (default). Most questions are unique, so the
#                            model can pass by memorizing question -> answer without the image.
#                ambiguous : N_SAMPLES/PER_GROUP question strings, each with PER_GROUP samples that
#                            have distinct answers AND distinct images (e.g. "what is the date?").
#                            The question alone cannot determine the answer, so only the image can.
#   PER_GROUP    samples per question in ambiguous mode (default: 16)
#   EPOCHS       epochs over the subset (default: 30)
#   RUN_DIR      output dir (default: /scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_overfit/<config name>_<jobid>)
#   METRICS_PATH also write metrics.txt here (default: ocr_to_qwen/metrics_overfit_<jobid>.txt)

set -euo pipefail

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

CONFIG=${CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json}
TRAIN_JSONL=${TRAIN_JSONL:-ocr_data/spdocvqa_qas/spdocvqa_train.projector.jsonl}
N_SAMPLES=${N_SAMPLES:-256}
SUBSET_MODE=${SUBSET_MODE:-random}
PER_GROUP=${PER_GROUP:-16}
EPOCHS=${EPOCHS:-30}
RUN_DIR=${RUN_DIR:-/scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_overfit/$(basename "$CONFIG" .json)_${SUBSET_MODE}_${SLURM_JOB_ID}}
METRICS_PATH=${METRICS_PATH:-$ROOT/ocr_to_qwen/metrics_overfit_${SLURM_JOB_ID}.txt}
mkdir -p "$RUN_DIR"

module load python/3.10
source deepseek_ocr/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

SUBSET="$RUN_DIR/train_subset.jsonl"
if [[ "$SUBSET_MODE" == "random" ]]; then
  # Fixed-seed random subset (not `head`: the file groups all questions of one image together).
  shuf -n "$N_SAMPLES" --random-source=<(yes) "$TRAIN_JSONL" > "$SUBSET"
elif [[ "$SUBSET_MODE" == "ambiguous" ]]; then
  python - "$TRAIN_JSONL" "$SUBSET" "$N_SAMPLES" "$PER_GROUP" <<'EOF'
import json, random, re, sys
from collections import defaultdict

src, dst, n_samples, per_group = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())
rng = random.Random(42)

groups = defaultdict(list)
for line in open(src):
    row = json.loads(line)
    groups[norm(row["user_prompt"])].append(row)

# Per question: keep at most one sample per answer and per image, then require PER_GROUP of them.
eligible = {}
for q in sorted(groups):
    rows = groups[q]
    rng.shuffle(rows)
    seen_ans, seen_img, picked = set(), set(), []
    for row in rows:
        a, img = norm(row["target_response"]), row["image_path"]
        if a in seen_ans or img in seen_img:
            continue
        seen_ans.add(a)
        seen_img.add(img)
        picked.append(row)
    if len(picked) >= per_group:
        eligible[q] = picked[:per_group]

n_groups = n_samples // per_group
if len(eligible) < n_groups:
    sys.exit(f"only {len(eligible)} questions have {per_group} distinct answers/images; need {n_groups}")
chosen = rng.sample(sorted(eligible), n_groups)
out = [row for q in chosen for row in eligible[q]]
rng.shuffle(out)
with open(dst, "w") as f:
    for row in out:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[subset] ambiguous: {n_groups} questions x {per_group} = {len(out)} samples ({len(eligible)} eligible questions)")
for q in chosen:
    print(f"[subset]   {q[:80]!r}")
EOF
else
  echo "[sbatch] ERROR: unknown SUBSET_MODE=$SUBSET_MODE" >&2
  exit 1
fi

echo "[sbatch] job=${SLURM_JOB_ID} node=$(hostname) partition=${SLURM_JOB_PARTITION}"
echo "[sbatch] config=$CONFIG"
echo "[sbatch] subset_mode=$SUBSET_MODE subset=$SUBSET ($(wc -l < "$SUBSET") samples, $(python -c "import json,sys;print(len({json.loads(l)['image_path'] for l in open(sys.argv[1])}))" "$SUBSET") images) epochs=$EPOCHS"
echo "[sbatch] run_dir=$RUN_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

GPU_LOG="$RUN_DIR/gpu_mem.csv"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 60 > "$GPU_LOG" &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT

# ---------------- train (no intermediate checkpoints; only final/) ----------------
echo "[sbatch] ===== train ====="
python ocr_to_qwen/train_dual_projector.py \
  --config "$CONFIG" \
  --train_jsonl "$SUBSET" \
  --output_dir "$RUN_DIR" \
  --num_epochs "$EPOCHS" \
  --save_steps 1000000000

# ---------------- eval on the SAME subset: right image vs swapped image ----------------
echo "[sbatch] ===== eval on training subset ====="
CONFIG="$CONFIG" \
CHECKPOINT_DIR="$RUN_DIR/final" \
EVAL_JSONL="$SUBSET" \
ABLATIONS="none:swap_image" \
OUT_DIR="$RUN_DIR/eval_train_subset" \
METRICS_PATH="$METRICS_PATH" \
  bash ocr_to_qwen/sbatch_eval_dual_projector.sh

echo "[sbatch] done."
echo "[sbatch]   run dir : $RUN_DIR"
echo "[sbatch]   metrics : $METRICS_PATH"
