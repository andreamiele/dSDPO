#!/bin/bash
# Baseline accuracy-vs-NFE sweep for diffusion-reasoning/gdsd_sudoku_llada on sudoku, at
# gen_length 128/256/512 (each run separately, output dirs kept apart). No --checkpoint_path:
# this evaluates the raw gdsd checkpoint itself, not a self-distillation adapter on top of it.
#
# Fresh, verified replacement for the cross_task_ckpt_compare.ipynb "gdsd_base"/"gdsd_base_L128"/
# "gdsd_base_L512" JSON entries (eval_results/fastdllm_gsm8k/all_results_gsm8k_sudoku_lcb.json),
# whose canvas/gen_length was never recoverable from this checkout -- see that notebook's own
# caveat. Same recipe as run_countdown_gdsd_baseline_L256_L512_eval.sh: block_length=32 throughout
# (-> 4 blocks at L=128, 8 at L=256, 16 at L=512), matching the gen_length/block_length convention
# established by the raw-LLaDA sudoku_instruct_{128,256,512}_* baseline probes in eval_baselines/.
# Threshold grid matches the existing gdsd_sd_ck<N> self-distillation series in the cached JSON
# (0.5-0.95) so new points are directly comparable.
#
# Usage:
#   ./run_sudoku_gdsd_baseline_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29721

MODEL=diffusion-reasoning/gdsd_sudoku_llada
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95)

run_eval () {  # $1=canvas  $2=thr
  local CANVAS="$1" THR="$2"
  local RUN_TAG="gdsd_sudoku_baseline_L${CANVAS}"
  local OUT="eval_results/fastdllm_sudoku/${RUN_TAG}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Sudoku | ${MODEL} | thr=${THR} | L=${CANVAS} ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset sudoku --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
}

for CANVAS in "${CANVASES[@]}"; do
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CANVAS" "$THR"
  done
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_sudoku/gdsd_sudoku_baseline_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Sudoku gdsd_sudoku_baseline L=128/256/512 eval complete."
