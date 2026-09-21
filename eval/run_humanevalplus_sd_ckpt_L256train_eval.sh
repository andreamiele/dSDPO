#!/bin/bash
# fast_dllm threshold sweep for the code self-distillation checkpoints (trained on KodCode via
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code.yaml /
# dsdpo_fast_sd_code_L256.sbatch, L=256 canvas, pure naive SD: beta=0.0, sd_teacher_reg=none),
# evaluated on HumanEval+ (evalplus/humanevalplus) -- the exact same checkpoints already
# evaluated on plain HumanEval by run_humaneval_sd_ckpt_L256train_eval.sh and on MBPP by
# run_mbpp_sd_ckpt_L256train_eval.sh, now scored against this expanded-test-suite variant as a
# third held-out benchmark (never trained on, same as the other two -- see the yaml's own header
# comment).
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same convention as
# run_humaneval_sd_ckpt_L256train_eval.sh: this run was trained at L=256, so 128/512 test whether it
# generalizes to a shorter/longer canvas than it saw in training. Output dirs are kept separate
# per canvas (humanevalplus_<RUN_NAME>_ck<step>_L<canvas>/thr<thr>/), prefixed the same way as
# MBPP's mbpp_<RUN_NAME>_... dirs so none of the three benchmarks collide under the shared
# "fastdllm_code" subtree.
#
# Base model is the plain instruct checkpoint (GSAI-ML/LLaDA-8B-Instruct) + LoRA adapter -- NOT a
# GDSD full-FT checkpoint like the countdown run, since this SD run trained a fresh LoRA directly
# on top of the instruct model (see the yaml's model_path).
#
# Usage:
#   ./run_humanevalplus_sd_ckpt_L256train_eval.sh [gpu_id,gpu_id]
# RUNDIR is hardcoded to where this specific run's checkpoints actually live on scicore.
set -e
cd "$(dirname "$0")"

RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_naive_18139361
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29824

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs, where you're manually picking free GPU
# ids. Under SLURM, --gres=gpu already restricts/manages this job's GPU visibility -- clobbering it
# with a hardcoded/passed-in device list can point the job at GPUs allocated to someone else's job
# (same convention as run_humaneval_sd_ckpt_L256train_eval.sh and eval_dparallel_sweep.sbatch). $GPU_LIST
# is still used for NUM_GPUS's count either way.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(500 1000 1500)  # same set already done for plain HumanEval; extend to (2000 2500)
                              # here too once/if those get evaluated on this benchmark (MBPP is
                              # already ahead, see run_mbpp_sd_ckpt_L256train_eval.sh)
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_code/humanevalplus_${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_humaneval_sd_ckpt_L256train_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ HumanEval+ | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset humanevalplus --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for STEP in "${CHECKPOINTS[@]}"; do
  CKPT_DIR="$RUNDIR/checkpoint-$STEP"
  if [ ! -d "$CKPT_DIR" ]; then
    echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
  fi
  for CANVAS in "${CANVASES[@]}"; do
    for THR in "${THRESHOLDS[@]}"; do
      run_eval "$CKPT_DIR" "$STEP" "$CANVAS" "$THR"
    done
  done
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has NO humaneval branch -- the actual
# code-execution/pass@1 scorer lives in the separate parser_json.py (parse_humaneval_answers,
# matched via "humaneval" in setup_name, which also matches "humanevalplus"; the function is
# dataset-agnostic and just executes whatever check(...) string was saved as ground_truth).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/humanevalplus_${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "HumanEval+ ${RUN_NAME} eval complete."
