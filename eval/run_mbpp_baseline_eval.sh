#!/bin/bash
# Baseline accuracy-vs-NFE sweep for the raw GSAI-ML/LLaDA-8B-Instruct model on MBPP (sanitized
# test split, 257 problems), BEFORE any self-distill LoRA adapter is applied on top of it
# (companion to run_mbpp_sd_ckpt_L256train_eval.sh's sd_code_fastdllm_L256_naive_18139361
# checkpoints -- same checkpoints already used for HumanEval, since MBPP is a second held-out
# eval benchmark for the same KodCode-trained "code" capability, never trained on directly; see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code.yaml's header comment). No
# --checkpoint_path: this evaluates the plain instruct model, no adapter.
#
# Cross-canvas: evaluated separately at gen_length 128, 256, AND 512 (block_length=32
# throughout -- 4/8/16 blocks respectively), same convention as run_humaneval_baseline_eval.sh.
# Output dirs are kept separate per canvas (mbpp_baseline_L<canvas>/thr<thr>/) under the same
# "fastdllm_code" subtree as the HumanEval runs.
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job
# that hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_mbpp_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29820

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts/manages this job's GPU visibility (same convention as run_humaneval_baseline_eval.sh and
# eval_dparallel_sweep.sbatch). $GPU_LIST is still used for NUM_GPUS's count either way.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="mbpp_baseline_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_humaneval_baseline_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ MBPP | ${MODEL} (baseline) | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset mbpp --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results (used by the gsm8k/math/countdown/sudoku eval
# scripts) has NO mbpp branch -- use parser_json.py instead (parse_mbpp_answers, which extracts
# the code, appends the MBPP assert-based test_list, and executes it).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/mbpp_baseline_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "MBPP baseline (raw LLaDA-8B-Instruct) cross-canvas eval complete."
