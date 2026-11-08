#!/bin/bash
# Re-run of the paper Countdown TSD ck2000 sweep (L=128/256) with --save_trace (per-token commit step/confidence).
# Same settings as run_countdown_gdsd_sd_ckpt_L128train_eval.sh, so outputs should match the saved ones.
#
# Usage:
#   ./run_countdown_trace_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

RUN_NAME=sd_countdown_gdsd_fastdllm_20260821_131637
STEP=2000
CKPT=../diffu-grpo/checkpoints/$RUN_NAME/checkpoint-$STEP
MODEL=diffusion-reasoning/gdsd_countdown_llada
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))
if [ -n "$SLURM_JOB_ID" ]; then CVD_ASSIGN=(); else CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST"); fi

[ -d "$CKPT" ] || { echo "CKPT not found: $CKPT"; exit 1; }
CANVASES=(256 128)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    OUT="eval_results/fastdllm_countdown_trace/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
    mkdir -p "$OUT"
    if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
      echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; continue
    fi
    echo "================ countdown | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} (trace) ================"
    env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
      --dataset countdown --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
      --remasking fast_dllm --threshold "$THR" --save_trace \
      --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
  done
done
