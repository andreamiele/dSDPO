#!/bin/bash
# low_confidence (fixed-step, no early exit) sweep for the raw GSAI-ML/LLaDA-8B-Instruct model
# on HumanEval, at gen_length 128/256/512.
#
# Companion to run_humaneval_baseline_eval.sh (the fast_dllm confidence-threshold sweep): this
# instead reproduces GDSD's own eval protocol (local checkout: ~/GDSD/math_eval/llada_eval/
# eval_llada.py) -- remasking=low_confidence, diffusion_steps = gen_length // 2, temperature=0,
# no early exit -- same convention as
# run_countdown_gdsd_paper_match_L128/L256/L512_low_confidence_eval.sh. Gives a fixed-step
# "slow decode" reference point per canvas (T=64@L128, T=128@L256, T=256@L512) to measure how
# much of fast_dllm's speedup (on both baseline and the SD checkpoints) comes from the
# early-exit decoder itself, versus self-distillation on top of it.
#
# NOTE: still goes through our own (non-canonical, docstring-only) HumanEval prompt/scoring
# harness -- see eval/parsers.py's extract_human_eval_prompt. This is an internal reference
# point, not a reproduction of GDSD's own published HumanEval numbers (their humaneval_instruct
# lm_eval task uses the canonical prompt).
#
# Idempotent: skips any T dir that already has NUM_GPUS *_generations.json files.
#
# Usage:
#   ./run_humaneval_baseline_low_confidence_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29819

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)

run_eval () {  # $1=canvas
  local CANVAS="$1" STEPS=$(( CANVAS / 2 ))
  local RUN_TAG="humaneval_baseline_low_confidence_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/T${STEPS}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} T=${STEPS} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ HumanEval | ${MODEL} (baseline) | low_confidence T=${STEPS} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset humaneval --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --diffusion_steps "$STEPS" --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  run_eval "$CANVAS"
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has no humaneval branch -- use parser_json.py
# instead (same reason as run_humaneval_baseline_eval.sh).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/humaneval_baseline_low_confidence_L*/T*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "HumanEval baseline low_confidence (fixed-step) eval complete."
