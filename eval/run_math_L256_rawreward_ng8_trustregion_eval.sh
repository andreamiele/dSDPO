#!/bin/bash
# Eval sweep for the MATH-500 L=256 raw-reward, num_generations=8, sd_teacher_reg=trust-region
# checkpoints (roster #17, see
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_math_rawreward_ng8_trustregion.yaml). Single-
# variable A/B against sd_math_fastdllm_L256_rawreward_ng8_17596996 (#4, plain rawreward_ng8) --
# tests whether anchoring the SD teacher to the frozen init model slows the progressive
# NFE-compression-without-accuracy drift every raw-reward run so far has shown (memory headline
# points 7/8).
#
# NOTE (2026-07-20): the first #17 attempt OOM'd on 2x L40S before saving any checkpoint (see
# memory roster) -- it was resubmitted to scicore (job 17766029) and is now producing checkpoints.
# RUN_NAME defaults to sd_math_fastdllm_L256_rawreward_ng8_trustregion_17766029 (confirmed present
# under diffu-grpo/checkpoints/ as of 2026-07-20; only checkpoint-250/500/750 exist so far --
# checkpoint-1000 will be picked up automatically once it lands, this just skips it until then).
#
# Evals checkpoint-500/1000 specifically (not auto-discovered, even though save_steps=250 in the
# yaml may produce more), full 0.6-0.99 threshold grid, gen_length=512 -- cross-canvas eval, same
# convention as #4/#11/#12 (run_math_L256_rawreward_ng8_eval.sh /
# run_math_L256_advantage_evalL512.sh): trained at L=256, given more room at inference time.
# Output dir suffix is _L512eval_ck<step>. Local run (torchrun on N GPUs). Idempotent (skips a thr
# dir once it has exactly $NUM_GPUS *_generations.json files). Run this on whichever machine
# actually holds the checkpoints -- copy diffu-grpo/checkpoints/<run_name> over first if it's on a
# different server.
#
# Usage:
#   ./run_math_L256_rawreward_ng8_trustregion_eval.sh [run_name] [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1  # model is already cached locally -- skip the huggingface.co HEAD check
                          # that hangs/retries on slow network links

RUN_NAME=${1:-sd_math_fastdllm_L256_rawreward_ng8_trustregion_17766029}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=30051

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
LLADA=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(500 1000)
THRESHOLDS=(0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(pass the real run_name as \$1 -- e.g. ./run_math_L256_rawreward_ng8_trustregion_eval.sh sd_math_fastdllm_L256_rawreward_ng8_trustregion_<jobid>)"
  echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=thr
  local CKPT="$1" STEP="$2" THR="$3"
  local OUT="eval_results/fastdllm_math/${RUN_NAME}_L512eval_ck${STEP}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | ${RUN_NAME} ck${STEP} | thr=${THR} | trained L=256, eval L=512, raw reward ng=8 trust-region ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 4 --gen_length 512 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for STEP in "${CHECKPOINTS[@]}"; do
  CKPT_DIR="$RUNDIR/checkpoint-$STEP"
  if [ ! -d "$CKPT_DIR" ]; then
    echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
  fi
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CKPT_DIR" "$STEP" "$THR"
  done
done

echo "==== accuracy / effective-tokens summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_math/${RUN_NAME}_L512eval_ck*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "MATH-500 ${RUN_NAME} eval complete."
