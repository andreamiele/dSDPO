#!/bin/bash
# Local (non-SLURM) launcher for the dParallel MATH-500 eval sweep on this workstation's 2 L40S
# GPUs. Runs BOTH decoder sweeps in one script: our fast_dllm confidence-threshold decoder (same
# grid as run_math_dparallel_confidence_eval.sh) and dParallel's own native entropy-threshold
# decoder (fast_dllm_entropy, same grid as run_math_dparallel_entropy_eval.sh) -- merged into a
# single local-only launcher instead of two separate scicore-style dual-purpose scripts, same
# convention as diffu-grpo/slurm_scripts/self_distill_fastdllm_countdown_gdsd_local.sh (direct
# CUDA_VISIBLE_DEVICES export, no SLURM_JOB_ID branching, since this is local-only).
#
# Output dirs match the scicore scripts exactly (eval_results/fastdllm_math/dparallel_L<canvas>/
# thr<thr> and .../dparallel_entropy_L<canvas>/thr<tau>), so results here are interchangeable
# with anything already produced by the scicore versions and drop straight into the same MATH-500
# plotting notebook.
#
# Pre-fetches the model as a SINGLE process before the first 2-rank torchrun call --
# Zigeng/dParallel-LLaDA-8B-instruct is NOT cached on this machine (checked via
# huggingface_hub.scan_cache_dir); without this, both ranks would race to download the same
# model simultaneously (same race-condition class fixed for the MBPP scripts, commit 9bc5252).
# No-op once cached.
#
# Idempotent: each cell skips if NUM_GPUS *_generations.json files already exist -> safe to
# resume after an interruption (runs sequentially, no walltime limit here unlike scicore).
#
# Usage:
#   ./run_math_dparallel_local.sh [gpu_id,gpu_id]
# Defaults to GPUs 0,1.
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
export CUDA_VISIBLE_DEVICES=$GPU_LIST
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=20052

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
CANVASES=(128 256 512)
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)
TAUS=(0.3 0.5 0.7 1.0)

echo "==== pre-fetching $MODEL (single process) ===="
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')"

run_eval () {  # $1=canvas  $2=thr/tau  $3=remasking  $4=run_tag_suffix ("" for confidence, "_entropy" for entropy)
  local CANVAS="$1" VAL="$2" REMASK="$3" TAG_SUFFIX="$4"
  local RUN_TAG="dparallel${TAG_SUFFIX}_L${CANVAS}"
  local OUT="eval_results/fastdllm_math/${RUN_TAG}/thr${VAL}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ${RUN_TAG} thr=${VAL} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MATH-500 | dParallel | ${REMASK} thr=${VAL} | L=${CANVAS} ================"
  torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking "$REMASK" --threshold "$VAL" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

echo "==== confidence-threshold sweep (fast_dllm) ===="
for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR" fast_dllm ""
  done
done

echo "==== native entropy-threshold sweep (fast_dllm_entropy) ===="
for CANVAS in "${CANVASES[@]}"; do
  for TAU in "${TAUS[@]}"; do
    run_eval "$CANVAS" "$TAU" fast_dllm_entropy "_entropy"
  done
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_math/dparallel_L*/thr*")) + \
         sorted(glob.glob("eval_results/fastdllm_math/dparallel_entropy_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "MATH-500 dParallel local eval (both decoders) complete."
