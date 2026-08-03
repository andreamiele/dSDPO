#!/bin/bash
# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) eval on MBPP with its NATIVE entropy-threshold
# decoder (arXiv:2509.26488 SS5.1). No prior dParallel MBPP sweep exists; this mirrors
# run_mbpp_dparallel_confidence_eval.sh's cross-canvas structure, using the same tau grid as the
# GSM8K/MATH-500 entropy sweeps (no code-specific tau calibration has been done).
#
# Cross-canvas: gen_length 128/256/512, block_length=32 throughout, matching
# run_mbpp_dparallel_confidence_eval.sh so the two dParallel MBPP curves overlay directly.
#
# Idempotent: skips any tau dir that already has NUM_GPUS *_generations.json files.
#
# Usage:
#   ./run_mbpp_dparallel_entropy_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)
TAUS=(0.3 0.5 0.7 1.0)

# Pre-fetch the model as a SINGLE process before the multi-rank torchrun sweep below -- see the
# race-condition note in run_gsm8k_dparallel_confidence_eval.sh. No-op if already cached.
echo "==== pre-fetching $MODEL (single process) ===="
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')"

run_eval () {  # $1=canvas  $2=tau
  local CANVAS="$1" TAU="$2"
  local RUN_TAG="mbpp_dparallel_entropy_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${TAU}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} tau=${TAU} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MBPP | dParallel | entropy tau=${TAU} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset mbpp --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm_entropy --threshold "$TAU" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for TAU in "${TAUS[@]}"; do
    run_eval "$CANVAS" "$TAU"
  done
done

echo "==== pass@1 / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/mbpp_dparallel_entropy_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "MBPP dParallel entropy-threshold eval complete."
