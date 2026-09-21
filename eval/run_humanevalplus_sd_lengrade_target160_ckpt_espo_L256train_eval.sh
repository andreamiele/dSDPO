#!/bin/bash
# fast_dllm threshold sweep for the ESPO-Code self-distillation checkpoint (trained on KodCode via
# diffu-grpo/slurm_scripts/self_distill_fastdllm_code_espo_L256_lengrade_target160.yaml /
# diffu-grpo/slurm_scripts/dsdpo_fast_sd_code_espo_L256_lengrade_target160.sbatch, L=256 canvas, length-graded SD weight: sd_length_penalty=1.0, sd_length_target=160 -- the ONLY change vs the naive ESPO-Code run,
# continuing from GSAI-ML/ESPO-Code rather than raw GSAI-ML/LLaDA-8B-Instruct), evaluated on
# HumanEval+ (evalplus/humanevalplus), the expanded-test-suite variant of HumanEval.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same convention as the countdown
# ESPO/GDSD eval scripts: this run was trained at L=256, so 128/512 test whether it generalizes to
# a shorter/longer canvas than it saw in training. Output dirs are kept separate per canvas
# (humanevalplus_${RUN_NAME}_ck<step>_L<canvas>/thr<thr>/) so none of the three benchmarks or
# canvases collide.
#
# Base model is the merged ESPO-Code checkpoint (GSAI-ML/ESPO-Code + GSAI-ML/LLaDA-8B-Instruct's
# tokenizer, see diffu-grpo/prepare_full_checkpoint.py) + a fresh LoRA adapter trained on top of
# it -- NOT the plain instruct checkpoint like the non-ESPO code SD runs.
#
# Usage:
#   ./run_humanevalplus_sd_lengrade_target160_ckpt_espo_L256train_eval.sh [gpu_id,gpu_id]
# RUNDIR is hardcoded to where this specific run's checkpoints actually live on scicore.
set -e
cd "$(dirname "$0")"

RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_espo_fastdllm_L256_lengrade_target160_22854403
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29835

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts this job's GPU visibility (same convention as the other code/countdown eval scripts).
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_code_llada
CHECKPOINTS=(500 1000 1500 2000 2500 3000)  # save_steps=500, save_total_limit=10, max_steps=5000 -> all survive on disk, but only eval up through ck3000 for now
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  exit 1
fi
if [ ! -d "$MODEL" ]; then
  echo "Merged base checkpoint not found: $MODEL"
  echo "(prepared via diffu-grpo/prepare_full_checkpoint.py and copied to scicore, or edit MODEL)"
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
  # precedent from the non-ESPO code eval scripts to avoid OOM.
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
# code-execution/pass@1 scorer lives in the separate parser_json.py
# (parse_humaneval_answers, matched via "humaneval" in setup_name, which also matches
# "humanevalplus"; the function is dataset-agnostic and just executes whatever
# check(...) string was saved as ground_truth).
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
