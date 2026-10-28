#!/bin/bash
#SBATCH --job-name=ocr2qwen_compare
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=14:00:00
#SBATCH --account=drjieliu
#SBATCH --partition=drjieliu-l40s
#SBATCH --mem=48g
#SBATCH --output=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C/ocr_to_qwen/logs/%x-%j.log
#SBATCH --mail-user=shengkai@umich.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#
# Short-run comparison of projector variants on the SAME data: each variant trains 1 epoch on
# the same fixed-seed random 5000-sample training subset, then evals the first 500 val samples
# with the right image (none) and a swapped image (swap_image). ~1.6 h per variant on 2x L40S.
#
# Variants (all start from the full-visual config):
#   base          fullvis as is (prefix K projected from DeepSeek's RoPE-rotated K; prompt prefilled without image)
#   keyv          visual_projector.key_source = "v" (prefix K projected from DeepSeek's position-free V)
#   prefill       model.prefill_with_visual = true (question tokens attend to the visual prefix)
#   keyv_prefill  both
#
# Usage (from anywhere):
#   sbatch ocr_to_qwen/sbatch_compare_variants.sh
#   sbatch --export=ALL,VARIANTS=base:keyv ocr_to_qwen/sbatch_compare_variants.sh
#
# Optional env overrides (pass via --export=ALL,KEY=VAL,...):
#   BASE_CONFIG  (default: ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json)
#   VARIANTS     ':'-separated subset of the variants above (default: all four)
#   N_TRAIN      training subset size (default: 5000)
#   EVAL_LIMIT   val samples (default: 500)
#   RUN_DIR      output root (default: /scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_compare/<jobid>)
#
# Summary table: ocr_to_qwen/metrics_compare_<jobid>.txt

set -euo pipefail

ROOT=/nfs/turbo/umms-drjieliu/proj/C2C_Deepseek_OCR/projector/C2C
cd "$ROOT"

BASE_CONFIG=${BASE_CONFIG:-ocr_to_qwen/configs/deepseek_ocr2_to_qwen25_14b_dual_projector_fullvis.json}
VARIANTS=${VARIANTS:-base:keyv:prefill:keyv_prefill}
N_TRAIN=${N_TRAIN:-5000}
EVAL_LIMIT=${EVAL_LIMIT:-500}
TRAIN_JSONL=ocr_data/spdocvqa_qas/spdocvqa_train.projector.jsonl
RUN_DIR=${RUN_DIR:-/scratch/drjieliu_root/drjieliu/shengkai/deepseek_to_qwen_compare/${SLURM_JOB_ID}}
SUMMARY="$ROOT/ocr_to_qwen/metrics_compare_${SLURM_JOB_ID}.txt"
mkdir -p "$RUN_DIR/configs"

module load python/3.10
source deepseek_ocr/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# Same fixed-seed random subset for every variant (not `head`: the file groups questions by image).
SUBSET="$RUN_DIR/train_subset.jsonl"
shuf -n "$N_TRAIN" --random-source=<(yes) "$TRAIN_JSONL" > "$SUBSET"

echo "[compare] job=${SLURM_JOB_ID} node=$(hostname) base_config=$BASE_CONFIG"
echo "[compare] variants=$VARIANTS subset=$SUBSET ($(wc -l < "$SUBSET") samples) eval_limit=$EVAL_LIMIT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

IFS=':,' read -r -a VARIANT_LIST <<< "$VARIANTS"
for V in "${VARIANT_LIST[@]}"; do
  CFG="$RUN_DIR/configs/$V.json"
  python - "$BASE_CONFIG" "$CFG" "$V" <<'EOF'
import json, sys
src, dst, variant = sys.argv[1:4]
cfg = json.load(open(src))
overrides = {
    "base": {},
    "keyv": {"key_source": "v"},
    "prefill": {"prefill_with_visual": True},
    "keyv_prefill": {"key_source": "v", "prefill_with_visual": True},
}
if variant not in overrides:
    sys.exit(f"unknown variant {variant}; expected one of {sorted(overrides)}")
o = overrides[variant]
if "key_source" in o:
    cfg["model"]["projector"]["params"]["visual_projector"]["key_source"] = o["key_source"]
if "prefill_with_visual" in o:
    cfg["model"]["prefill_with_visual"] = o["prefill_with_visual"]
json.dump(cfg, open(dst, "w"), indent=2, ensure_ascii=False)
EOF

  VDIR="$RUN_DIR/$V"
  mkdir -p "$VDIR"
  echo "[compare] ===== variant=$V: train ====="
  if ! python ocr_to_qwen/train_dual_projector.py \
        --config "$CFG" \
        --train_jsonl "$SUBSET" \
        --output_dir "$VDIR" \
        --num_epochs 1 \
        --save_steps 1000000000 2>&1 | tee "$VDIR/train.log"; then
    echo "[compare] WARNING: variant=$V training failed; skipping its eval" >&2
    continue
  fi

  echo "[compare] ===== variant=$V: eval ====="
  CONFIG="$CFG" CHECKPOINT_DIR="$VDIR/final" EVAL_LIMIT="$EVAL_LIMIT" ABLATIONS="none:swap_image" \
  OUT_DIR="$VDIR/eval" \
    bash ocr_to_qwen/sbatch_eval_dual_projector.sh \
    || echo "[compare] WARNING: variant=$V eval failed" >&2
done

# ---------------- summary across variants ----------------
echo "[compare] ===== summary ====="
python - "$RUN_DIR" "${VARIANT_LIST[@]}" <<'EOF' | tee "$SUMMARY"
import json, os, re, sys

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

def load(path):
    if not os.path.exists(path):
        return None
    return [r for r in map(json.loads, open(path)) if "error" not in r and r["loss"] is not None]

def train_tail_loss(path, frac=0.2):
    """Mean optimizer-step loss over the last `frac` of updates (from the tqdm postfix)."""
    if not os.path.exists(path):
        return None
    steps = {}
    for line in open(path, errors="ignore").read().replace("\r", "\n").splitlines():
        m = re.search(r"train:.*?(\d+)/(\d+).*?loss=([\d.]+), avg_loss", line)
        if m:
            steps[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
    if not steps:
        return None
    total = max(t for t, _ in steps.values())
    tail = [l for s, (_, l) in steps.items() if s > total * (1 - frac)]
    return sum(tail) / len(tail) if tail else None

run_dir, variants = sys.argv[1], sys.argv[2:]
print(f"{'variant':14s} {'train_loss':>10s} {'val_loss':>8s} {'swap_loss':>9s} {'d_swap':>7s} {'EM':>6s} {'ANLS':>6s} {'swap_ANLS':>9s}")
for v in variants:
    vd = os.path.join(run_dir, v)
    tl = train_tail_loss(os.path.join(vd, "train.log"))
    a = load(os.path.join(vd, "eval", "none", "val_predictions.jsonl"))
    b = load(os.path.join(vd, "eval", "swap_image", "val_predictions.jsonl"))
    tls = f"{tl:.4f}" if tl is not None else "-"
    if not a or not b:
        print(f"{v:14s} {tls:>10s}   (eval missing)")
        continue
    bl = {r["idx"]: r["loss"] for r in b}
    paired = [bl[r["idx"]] - r["loss"] for r in a if r["idx"] in bl]
    la = sum(r["loss"] for r in a) / len(a)
    lb = sum(r["loss"] for r in b) / len(b)
    em = sum(norm(r["prediction"]) == norm(r["target_response"]) for r in a) / len(a)
    an = sum(anls(r["prediction"], r["target_response"]) for r in a) / len(a)
    bn = sum(anls(r["prediction"], r["target_response"]) for r in b) / len(b)
    print(f"{v:14s} {tls:>10s} {la:8.4f} {lb:9.4f} {sum(paired)/len(paired):+7.4f} {em:6.3f} {an:6.3f} {bn:9.3f}")
print("\ntrain_loss = mean step loss over the last 20% of updates; d_swap = paired val loss(swap_image) - loss(none):")
print("larger d_swap = the model relies more on the actual image.")
EOF

echo "[compare] done. summary: $SUMMARY  run dir: $RUN_DIR"
