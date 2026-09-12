#!/bin/bash
# Paper-protocol sanity check for the merged ESPO countdown checkpoint (before any SD
# training), at gen_length=128.
#
# run_countdown_espo_baseline_eval.sh sweeps `--remasking fast_dllm`, a confidence-threshold
# early-exit decode -- NOT what the ESPO paper's own reported Countdown numbers use. Same gap
# already confirmed on GDSD: its fast_dllm baseline tops out at 74.6% (thr=0.99) vs 80.1% under
# this fixed-step protocol (run_countdown_gdsd_paper_match_L128_low_confidence_eval.sh), much
# closer to the GDSD paper's own reported number. This script reproduces that same paper-style
# protocol (gen_length=128, block_length=32, diffusion_steps=64, remasking=low_confidence --
# fixed-step, no early exit) against the ESPO checkpoint, to check whether the ~57-61% ceiling
# seen in the fast_dllm sweep is a decode-protocol artifact rather than something wrong with the
# checkpoint/merge itself.
#
# PRECONDITION: the merged ESPO base checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada (see
# merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch).
#
# Usage:
#   ./run_countdown_espo_paper_match_L128_low_confidence_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29721

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada
RUN_TAG=espo_countdown_baseline_paper_match
OUT="eval_results/fastdllm_countdown/${RUN_TAG}/T64"

if [ ! -d "$MODEL" ]; then
  echo "Merged base checkpoint not found: $MODEL"
  echo "(run merge_lora_checkpoint.py / slurm_scripts/merge_espo_countdown.sbatch first, or edit MODEL)"
  exit 1
fi

mkdir -p "$OUT"
if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
  echo "---- paper-match run already done, skipping ----"
else
  echo "================ Countdown | ESPO baseline | low_confidence T=64 | L=128 ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length 128 --block_length 32 \
    --diffusion_steps 64 --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
fi

echo "==== accuracy summary ===="
python3 -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
echo "Countdown ${RUN_TAG} paper-match eval complete."
