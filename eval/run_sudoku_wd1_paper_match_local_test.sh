#!/bin/bash
# LOCAL test/sanity-check: evaluate the merged WD1 Sudoku checkpoint
# (diffusion-reasoning/sudoku-wll-neg-pos-2500, a LoRA on GSAI-ML/LLaDA-8B-Instruct, merged via
# ../diffu-grpo/merge_lora_checkpoint.py into diffu-grpo/checkpoints/merged/wd1_sudoku_2500_llada)
# using WD1's OWN reported decoding protocol -- not fast_dllm.
#
# WD1's own eval code (github.com/xiaohangt/wd1, wd1/eval/evalR.py, invoked by
# eval/run_eval_all.sh) hardcodes remasking="low_confidence" and forces
# diffusion_steps = gen_length // 2 (temperature=0.0, cfg_scale=0.0) -- a fixed-step,
# no-early-exit decode that averages ~2 tokens unmasked per step (matching the user's recollection
# of "top-2 confidence decoding"), same family as GDSD's and ESPO's own paper-match protocols
# (run_countdown_gdsd_paper_match_L128_low_confidence_eval.sh /
# run_countdown_espo_paper_match_*... -- see git history). Their own run_eval_all.sh sweeps
# gen_length in {512, 256} for Sudoku/Countdown (no 128), checkpoints {1000,2500,4000,5000} for
# Sudoku -- checkpoint 2500 (this one) is one of their own swept checkpoints.
#
# Prompt template: wd1/eval/sudoku.py's SUDOKU_SYSTEM_PROMPT is byte-identical to this repo's own
# eval/sudoku.py, so no prompt changes are needed -- our existing --dataset sudoku loader is
# already the correct one to use.
#
# This is a LOCAL sanity check (run directly on this workstation's GPUs against the merged
# checkpoint on local disk), not a scicore sbatch -- just to confirm the merge produced a working
# checkpoint and to get a first read on WD1's own reported Sudoku accuracy (paper: 76.4% @256,
# 62.8% @512) before building out the fast_dllm baseline sweep (run_sudoku_wd1_baseline_eval.sh).
#
# Usage:
#   ./run_sudoku_wd1_paper_match_local_test.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29731

MODEL=../diffu-grpo/checkpoints/merged/wd1_sudoku_2500_llada
RUN_TAG=wd1_sudoku_2500_paper_match

if [ ! -d "$MODEL" ]; then
  echo "Merged checkpoint not found: $MODEL"
  echo "(run: cd ../diffu-grpo && python3 merge_lora_checkpoint.py --lora_path diffusion-reasoning/sudoku-wll-neg-pos-2500 --output_dir checkpoints/merged/wd1_sudoku_2500_llada)"
  exit 1
fi

# gen_length -> (diffusion_steps, batch_size), matching wd1's own run_eval_all.sh exactly
# (diffusion_steps = gen_length // 2; batch_size 16 @256, 8 @512).
run_eval () {  # $1=gen_length  $2=diffusion_steps  $3=batch_size
  local GEN_LEN="$1" STEPS="$2" BS="$3"
  local OUT="eval_results/fastdllm_sudoku/${RUN_TAG}/T${STEPS}_L${GEN_LEN}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${GEN_LEN} T=${STEPS} already done, skipping ----"; return 0
  fi
  echo "================ Sudoku | WD1 (sudoku-wll-neg-pos-2500) | low_confidence T=${STEPS} | L=${GEN_LEN} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset sudoku --batch_size "$BS" --gen_length "$GEN_LEN" --block_length 32 \
    --diffusion_steps "$STEPS" --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

run_eval 256 128 16
run_eval 512 256 8

echo "==== accuracy summary ===="
python3 - <<PYEOF
import glob
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_sudoku/${RUN_TAG}/*")):
    print(f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Sudoku WD1 paper-match local test complete."
