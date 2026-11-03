#!/bin/bash
# Dream-7B-Instruct base model on 64 GSM8K problems (fast_dllm thr0.9, L=256), at batch size 1 and 8.
# Checks that Dream runs in our eval pipeline, its output format parses, and padding doesn't hurt.
#
# Usage:
#   ./run_gsm8k_dream_check_eval.sh [gpu_id]
set -e
cd "$(dirname "$0")"

MODEL=Dream-org/Dream-v0-Instruct-7B
GPU=${1:-0}
LIMIT=64
ROOT=eval_results_dream/gsm8k/check

for BS in 1 8; do
  OUT="$ROOT/bs$BS"
  mkdir -p "$OUT"
  echo "================ GSM8K | Dream base | thr=0.9 | L=256 | bs=$BS | limit=$LIMIT ================"
  CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc_per_node 1 --master_port $((29500 + GPU)) eval.py \
    --dataset gsm8k --batch_size "$BS" --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold 0.9 --limit "$LIMIT" \
    --model_path "$MODEL" --suffix "dream_check_bs$BS" --output_dir "$OUT"
done

echo "==== accuracy / NFE ===="
python3 - <<PYEOF
import contextlib, glob, io, json, re
import numpy as np
from parse_and_get_acc import aggregate_results

for bs in (1, 8):
    d = "$ROOT/bs%d" % bs
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        aggregate_results(directory=d)
    acc = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
    gens = [g for fp in glob.glob(f"{d}/*_generations.json") for g in json.load(open(fp))["generations"]]
    has_answer = np.mean(["<answer>" in g["generations"] for g in gens])
    print(f"bs={bs}: acc={acc.group(1) if acc else '?'}%  mean NFE={np.mean([g['nfe'] for g in gens]):.1f}  "
          f"<answer> tag in {100 * has_answer:.0f}% of outputs")

# A few raw bs=1 outputs to inspect format and stop tokens
gens = [g for fp in glob.glob("$ROOT/bs1/*_generations.json") for g in json.load(open(fp))["generations"]]
for g in gens[:3]:
    print("-" * 100)
    print("GT:", g["ground_truth"])
    print(repr(g["generations"]))
PYEOF
