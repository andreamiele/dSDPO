#!/bin/bash
# Baseline accuracy-vs-NFE sweep for diffusion-reasoning/gdsd_countdown_llada on countdown,
# BEFORE any self-distill training on top of it (see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_countdown_gdsd.yaml). No --checkpoint_path:
# this evaluates the raw gdsd checkpoint itself, not a LoRA adapter on top of it.
# gen_length/block_length match the planned SD training config (L=128, block=32).
#
# Usage:
#   ./run_countdown_gdsd_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29711

MODEL=diffusion-reasoning/gdsd_countdown_llada
RUN_TAG=gdsd_countdown_baseline
THRESHOLDS="0.5 0.6 0.7 0.8 0.9 0.95 0.99"

run_eval () {  # $1=thr
  local THR="$1"
  local OUT="eval_results/fastdllm_countdown/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ${MODEL} | thr=${THR} | L=128 ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length 128 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for THR in $THRESHOLDS; do
  run_eval "$THR"
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_countdown/${RUN_TAG}/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown ${RUN_TAG} baseline eval complete."
