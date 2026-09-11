#!/bin/bash
# Baseline accuracy-vs-NFE sweep for the merged ESPO countdown checkpoint, BEFORE any
# self-distill training on top of it (see diffu-grpo/slurm_scripts/self_distill_fastdllm_
# countdown_espo_L128.yaml / self_distill_fastdllm_countdown_espo_L256.yaml). No
# --checkpoint_path: this evaluates the raw merged ESPO checkpoint itself, not a LoRA SD
# adapter on top of it -- same convention as run_countdown_gdsd_baseline_eval.sh /
# run_countdown_gdsd_baseline_L256_L512_eval.sh, just for the ESPO base instead of GDSD.
#
# Cross-canvas: evaluated separately at gen_length 128, 256, AND 512 (block_length=32
# throughout), matching every ESPO SD checkpoint sweep (run_countdown_espo_sd_ckpt_L128train_
# eval.sh / _L256train_eval.sh). Output dirs: espo_countdown_baseline/thr<thr>/ for L=128,
# espo_countdown_baseline_L256/thr<thr>/ and espo_countdown_baseline_L512/thr<thr>/ for the
# other two -- same naming convention as the gdsd baseline dirs, so the notebook loader can
# reuse the identical (label, subtree) pattern.
#
# PRECONDITION: the merged ESPO base checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada (see
# merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch).
#
# Usage:
#   ./run_countdown_espo_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29717

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts this job's GPU visibility (same convention as the ESPO SD checkpoint eval scripts).
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$MODEL" ]; then
  echo "Merged base checkpoint not found: $MODEL"
  echo "(run merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch first, or edit MODEL)"
  exit 1
fi

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="espo_countdown_baseline"
  if [ "$CANVAS" != "128" ]; then
    RUN_TAG="espo_countdown_baseline_L${CANVAS}"
  fi
  local OUT="eval_results/fastdllm_countdown/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ESPO baseline | thr=${THR} | L=${CANVAS} ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_countdown/espo_countdown_baseline*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown ESPO baseline eval complete."
