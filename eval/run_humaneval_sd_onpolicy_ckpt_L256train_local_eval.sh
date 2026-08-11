#!/bin/bash
# fast_dllm threshold sweep for the ON-POLICY code self-distillation checkpoints (trained on
# KodCode via diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code_onpolicy.yaml, L=256
# canvas, num_iterations=1 + sd_mc_samples=4 in place of the naive run's num_iterations=4 --
# isolates on-policy-vs-off-policy as the only variable, same total step budget as the naive run,
# see the yaml's header comment), evaluated on the held-out HumanEval benchmark (164 problems,
# never trained on). Same convention as run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh
# (the length-graded run's HumanEval eval) except this is LOCAL-only: checkpoints live directly
# under diffu-grpo/checkpoints/ on this workstation (not scicore), so RUNDIR is a relative local
# path and there's no SLURM_JOB_ID branching on CUDA_VISIBLE_DEVICES (same local convention as
# run_math_L256_rawreward_ng4_trustregion_eval.sh / run_math_dparallel_local.sh). MBPP companion:
# run_mbpp_sd_onpolicy_ckpt_L256train_local_eval.sh -- same checkpoints, same RUNDIR, different
# benchmark.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same convention as the naive run's
# eval scripts: this run was trained at L=256, so 128/512 test whether it generalizes to a
# shorter/longer canvas than it saw in training. Output dirs are kept separate per canvas
# (..._ck<step>_L<canvas>/thr<thr>/) so none of the three collide.
#
# Base model is the plain instruct checkpoint (GSAI-ML/LLaDA-8B-Instruct) + LoRA adapter.
#
# Usage:
#   ./run_humaneval_sd_onpolicy_ckpt_L256train_local_eval.sh [run_name] [gpu_id,gpu_id]
# RUN_NAME defaults to sd_code_fastdllm_L256_onpolicy_19632262 (confirmed present under
# diffu-grpo/checkpoints/ as of 2026-08-06, checkpoints 3000 through 5500 exist, save_steps=250).
set -e
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1  # model is already cached locally -- skip the huggingface.co HEAD check
                          # that hangs/retries on slow network links

RUN_NAME=${1:-sd_code_fastdllm_L256_onpolicy_19632262}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29825

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
MODEL=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(3000 3500 4000 4500 5000 5500)
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(pass the real run_name as \$1 -- e.g. ./run_humaneval_sd_onpolicy_ckpt_L256train_local_eval.sh sd_code_fastdllm_L256_onpolicy_HHMMSS)"
  echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_code/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ HumanEval | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset humaneval --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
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
# code-execution/pass@1 scorer lives in parser_json.py (parse_humaneval_answers, which extracts
# the code, appends the HumanEval check(entry_point) test, and executes it).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "HumanEval ${RUN_NAME} eval complete."
