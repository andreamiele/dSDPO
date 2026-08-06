#!/bin/bash
# Length-distribution probe for MATH-500, BASE MODEL ONLY (no SD checkpoint), at gen_length=512.
#
# Why: the correct-answer effective-length stats we have at L=256 (median~238, p90~253-257,
# right up against the 256 cap; see diffu_sdpo_math_fastdllm_ckpt{500,1000,1500}) are
# right-censored -- rollouts that "wanted" to run past 256 got cut off, so we can't tell from
# that data whether MATH naturally needs more room. This measures the TRUE, uncapped natural
# length distribution at L=512 with the untrained base model, so sd_length_target for an L=512
# length-graded MATH self-distill run can be picked from real data (the same way 160 was picked
# for GSM8K at L=128), instead of guessed.
#
# Local run (2x L40S). Idempotent (skips a thr dir if *_generations.json already exists). Prints
# percentile stats of `effective_tokens` (parse_and_get_acc's tiktoken cl100k_base proxy, same
# metric as "eff-len" everywhere else in this repo) over CORRECT rollouts at the end.
set -e
cd "$(dirname "$0")"

GPU_IDS=(0 1)
GPU_LIST=$(IFS=,; echo "${GPU_IDS[*]}")
NUM_GPUS=${#GPU_IDS[@]}
MASTER_PORT=29511

LLADA=GSAI-ML/LLaDA-8B-Instruct
OUT_ROOT=eval_results/fastdllm_math/base_L512_probe

run_eval () {  # $1=thr
  local THR="$1" OUT="$OUT_ROOT/thr$1"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- thr=$THR already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | base | thr=$THR | L=512 length probe ================"
  CUDA_VISIBLE_DEVICES=$GPU_LIST torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset math --batch_size 4 --gen_length 512 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$LLADA" --output_dir "$OUT"
}

# Full grid, matching the threshold coverage of the L=512 length-graded checkpoints
# (sd_math_fastdllm_L512_lengrade_20260713_090723_ck{500,1000}) so base@L=512 is a fair,
# fully-comparable frontier -- not just the two length-probe points (0.8/0.9). Idempotent, so
# re-running only fills in the new thresholds.
for THR in 0.6 0.7 0.8 0.9 0.95 0.99; do
  run_eval "$THR"
done

echo "==== length distribution (correct rollouts, effective_tokens) ===="
python3 - <<PYEOF
import glob, statistics
from parse_and_get_acc import parse_math_answers

for thr in ["0.6", "0.7", "0.8", "0.9", "0.95", "0.99"]:
    files = glob.glob(f"$OUT_ROOT/thr{thr}/*_generations.json")
    if not files:
        print(f"thr={thr}: no files found"); continue
    items = []
    for f in files:
        _, _, its, _ = parse_math_answers(json_path=f)
        items.extend(its)
    correct = sorted(it["effective_tokens"] for it in items if it["is_correct"])
    all_lens = [it["effective_tokens"] for it in items]
    if not correct:
        print(f"thr={thr}: no correct items out of {len(all_lens)}"); continue
    n = len(correct)

    def pct(p):
        return correct[min(n - 1, int(p * n))]

    acc = len(correct) / len(all_lens) * 100
    print(
        f"thr={thr}  n_correct={n}/{len(all_lens)}  acc={acc:.1f}%  "
        f"mean={statistics.mean(correct):.1f}  median={statistics.median(correct):.1f}  "
        f"stdev={statistics.pstdev(correct):.1f}  "
        f"CV={statistics.pstdev(correct) / statistics.mean(correct):.2f}  "
        f"p50={pct(0.5)}  p75={pct(0.75)}  p90={pct(0.9)}  p95={pct(0.95)}  max={max(correct)}"
    )
PYEOF
echo "MATH-500 base L=512 length probe complete."
