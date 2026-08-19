#!/bin/bash
# Smoke test for LiveCodeBench (release_v5 subset, ~150 problems cached locally by
# cache_livecodebench_subset.py) against the raw GSAI-ML/LLaDA-8B-Instruct model, no
# self-distill adapter. Single config only (not a full threshold/canvas sweep like the
# other baseline scripts) -- this is a first validation run of a brand-new harness:
# gen_length=256, fast_dllm threshold=0.9.
#
# Reports pass@1 (official semantics: public+private tests must ALL pass) AND the
# effective-token/truncation rate, which answers whether gen_length=256 is actually enough
# room for LiveCodeBench-style solutions (harder/longer than HumanEval/MBPP).
#
# Usage:
#   ./run_livecodebench_smoke_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=GSAI-ML/LLaDA-8B-Instruct
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))  # per-job unique, not fixed -- avoids EADDRINUSE when jobs co-locate on one node
CANVAS=256
THR=0.9

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

RUN_TAG="livecodebench_smoke_L${CANVAS}"
OUT="eval_results/fastdllm_code/${RUN_TAG}/thr${THR}"
mkdir -p "$OUT"

if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
  echo "---- L=${CANVAS} thr=${THR} already done, skipping ----"
else
  echo "================ LiveCodeBench (smoke) | ${MODEL} (baseline) | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset livecodebench --batch_size 4 --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --suffix "$RUN_TAG" --output_dir "$OUT"
fi

echo "==== pass@1 / NFE / truncation summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results, count_effective_tokens

files = glob.glob("$OUT/*_generations.json")
nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
nfe = float(np.mean(nfes)) if nfes else None
print(f"--- $OUT  (mean NFE={nfe:.1f}) ---" if nfe else f"--- $OUT ---")
aggregate_results(directory="$OUT")

# does gen_length=256 actually fit? report the raw-generation effective-token distribution,
# separately for problems that hit the canvas ceiling (likely truncated) vs not.
gens = [g for fp in files for g in json.load(open(fp))["generations"]]
eff = sorted(count_effective_tokens(g["generations"]) for g in gens)
if eff:
    n = len(eff)
    at_cap = sum(1 for e in eff if e >= $CANVAS - 4)  # a few tokens of slack for stop/eos
    print(f"effective_tokens: n={n} mean={sum(eff)/n:.1f} median={eff[n//2]} "
          f"p90={eff[int(n*0.9)]} max={eff[-1]} | at/near {$CANVAS}-token cap: {at_cap}/{n} "
          f"({100*at_cap/n:.0f}%) -- these were likely truncated, i.e. L={$CANVAS} doesn't fit them")
PYEOF
echo "LiveCodeBench smoke eval complete."
