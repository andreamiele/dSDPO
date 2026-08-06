#!/bin/bash
# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) eval on GSM8K with its NATIVE entropy-threshold
# decoder (arXiv:2509.26488 SS5.1): commit masked tokens whose predictive entropy < tau (nats),
# argmin-entropy fallback. Cross-canvas: gen_length 128/256/512, matching
# run_gsm8k_dparallel_confidence_eval.sh so the two dParallel GSM8K curves overlay directly.
#
# NOTE: supersedes the single-canvas (L=256 only) version originally run on UvA IVI/delta
# (slurm_scripts/eval_dparallel_entropy_sweep.sbatch, flat output dir
# eval_results/fastdllm/dparallel_entropy/thr<tau>) -- see the directory-scheme note in
# run_gsm8k_dparallel_confidence_eval.sh; this writes to dparallel_entropy_L<canvas>/thr<tau>
# instead, which does not automatically merge with the old UvA L=256 data.
#
# TAUS = 0.3/0.5/0.7/1.0: paper uses 0.45/0.5 for GSM8K; lower tau = more conservative/higher NFE,
# higher tau = more aggressive.
#
# Idempotent: skips any tau dir that already has NUM_GPUS *_generations.json files.
#
# Usage:
#   ./run_gsm8k_dparallel_entropy_eval.sh [gpu_id,gpu_id]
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

run_eval () {  # $1=canvas  $2=tau
  local CANVAS="$1" TAU="$2"
  local RUN_TAG="dparallel_entropy_L${CANVAS}"
  local OUT="eval_results/fastdllm/${RUN_TAG}/thr${TAU}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} tau=${TAU} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ GSM8K | dParallel | entropy tau=${TAU} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset gsm8k --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm_entropy --threshold "$TAU" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for TAU in "${TAUS[@]}"; do
    run_eval "$CANVAS" "$TAU"
  done
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm/dparallel_entropy_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "GSM8K dParallel entropy-threshold eval complete."
