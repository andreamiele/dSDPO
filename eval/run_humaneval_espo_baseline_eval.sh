#!/bin/bash
# Baseline accuracy-vs-NFE sweep for the merged ESPO-Code checkpoint on HumanEval, BEFORE any
# self-distill LoRA adapter is applied on top of it (companion to
# run_humaneval_sd_ckpt_espo_L256train_eval.sh's sd_code_espo_fastdllm_L256_22854402 /
# _lengrade_target160_22854403 checkpoints). No --checkpoint_path: this evaluates the raw merged
# ESPO-Code checkpoint itself, not a self-distillation adapter on top of it -- same convention as
# run_countdown_espo_baseline_eval.sh.
#
# Cross-canvas: evaluated separately at gen_length 128, 256, AND 512 (block_length=32
# throughout -- 4/8/16 blocks respectively). Output dirs are kept separate per canvas
# (humaneval_espo_baseline_L<canvas>/thr<thr>/) under the same "fastdllm_code" subtree as the
# non-ESPO HumanEval runs, matching that convention (every canvas gets an explicit L<canvas>
# suffix, unlike the countdown baseline's bare-L128 convention).
#
# PRECONDITION: the merged ESPO-Code checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_code_llada (prepared locally via
# diffu-grpo/prepare_full_checkpoint.py and copied to scicore).
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job
# that hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_humaneval_espo_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=/scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_code_llada
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29841

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs -- under SLURM, --gres=gpu already
# restricts/manages this job's GPU visibility (same convention as run_humaneval_baseline_eval.sh).
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$MODEL" ]; then
  echo "Merged base checkpoint not found: $MODEL"
  echo "(prepared via diffu-grpo/prepare_full_checkpoint.py and copied to scicore, or edit MODEL)"
  exit 1
fi

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="humaneval_espo_baseline_L${CANVAS}"
  local OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; match the batch_size=4-at-L512
  # precedent from run_humaneval_baseline_eval.sh to avoid OOM.
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ HumanEval | ESPO-Code (baseline) | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset humaneval --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
# NOTE: parse_and_get_acc.py's aggregate_results has NO humaneval branch -- use parser_json.py
# instead (parse_humaneval_answers, which extracts the code, appends the HumanEval
# check(entry_point) test, and executes it).
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/humaneval_espo_baseline_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d, save_detailed=False)
PYEOF
echo "HumanEval ESPO-Code baseline eval complete."
