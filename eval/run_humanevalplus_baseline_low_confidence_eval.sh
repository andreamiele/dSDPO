#!/bin/bash
# low_confidence (fixed-step, no early exit) sweep for the raw GSAI-ML/LLaDA-8B-Instruct model
# on HumanEval+ (evalplus/humanevalplus), at gen_length 128/256/512.
#
# Companion to run_humanevalplus_baseline_eval.sh (the fast_dllm confidence-threshold sweep on the
# same benchmark) and the exact HumanEval-Plus counterpart of
# run_humaneval_baseline_low_confidence_eval.sh: same protocol (remasking=low_confidence,
# diffusion_steps = gen_length // 2, temperature=0, no early exit), same fixed-step "slow decode"
# reference point per canvas (T=64@L128, T=128@L256, T=256@L512), just against evalplus's
# expanded HumanEval+ test suite instead of plain openai/openai_humaneval.
#
# NOTE: still goes through our own (non-canonical, docstring-only) HumanEval prompt/scoring
# harness -- see eval/parsers.py's extract_human_eval_prompt and eval/human_eval_plus.py. Kept
# deliberately identical in protocol to plain HumanEval (see run_humaneval_baseline_low_confidence_eval.sh's
# own note) so HumanEval and HumanEval+ numbers stay comparable to each other, at the cost of not
# reproducing GDSD's/evalplus's canonical completion-style harness.
#
# Idempotent: skips any T dir that already has NUM_GPUS *_generations.json files.
#
# Usage:
#   ./run_humanevalplus_baseline_low_confidence_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29822

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)

run_eval () {  # $1=canvas
  local CANVAS="$1" STEPS=$(( CANVAS / 2 ))
  local RUN_TAG="humanevalplus_baseline_low_confidence_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/T${STEPS}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} T=${STEPS} already done, skipping ----"; return 0
  fi
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ HumanEval+ | ${MODEL} (baseline) | low_confidence T=${STEPS} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset humanevalplus --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --diffusion_steps "$STEPS" --remasking low_confidence \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  run_eval "$CANVAS"
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has no humaneval branch -- use parser_json.py
# instead. Its "humaneval" in setup_name branch also matches "humanevalplus" (substring), and
# parse_humaneval_answers is dataset-agnostic -- it just executes whatever check(...) test string
# was stored as ground_truth, which for this dataset is evalplus's expanded test suite.
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/humanevalplus_baseline_low_confidence_L*/T*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "HumanEval+ baseline low_confidence (fixed-step) eval complete."
