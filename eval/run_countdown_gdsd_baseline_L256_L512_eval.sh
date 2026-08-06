#!/bin/bash
# Baseline accuracy-vs-NFE sweep for diffusion-reasoning/gdsd_countdown_llada on countdown at
# gen_length 256 AND 512 (each run separately, output dirs kept apart). No --checkpoint_path:
# this evaluates the raw gdsd checkpoint itself, not a LoRA adapter on top of it.
#
# Companion to run_countdown_gdsd_baseline_eval.sh (L=128, kept separate). Same checkpoint,
# same thresholds; block_length=32 throughout (-> 8 blocks at L=256, 16 at L=512). Output dirs
# match what eval/plots_fastdllm_countdown_L256.ipynb already expects:
# gdsd_countdown_baseline_L256/thr<thr>/ and gdsd_countdown_baseline_L512/thr<thr>/.
#
# Usage:
#   ./run_countdown_gdsd_baseline_L256_L512_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29715

MODEL=diffusion-reasoning/gdsd_countdown_llada
CANVASES=(256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="gdsd_countdown_baseline_L${CANVAS}"
  local OUT="eval_results/fastdllm_countdown/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ${MODEL} | thr=${THR} | L=${CANVAS} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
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

for d in sorted(glob.glob("eval_results/fastdllm_countdown/gdsd_countdown_baseline_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown baseline L=256/L=512 eval complete."
