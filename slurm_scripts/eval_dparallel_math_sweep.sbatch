#!/bin/bash
#SBATCH --job-name=eval_dparallel_math
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) MATH-500 eval under OUR harness with the SAME
# confidence-threshold (fast_dllm) decoder and thresholds {0.6..0.95} as the base LLaDA + distilled
# 186911 MATH runs (job 187042) -> directly comparable on the MATH acc-vs-NFE Pareto. Output ->
# eval_results/fastdllm_math/dparallel/thr* (own subdir, no clash with baseline/ or sd186911_*).
# L=256 gen, block=32, greedy, bs=8, 2 GPUs, NFE tracked, is_equiv grading. Idempotent.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

for THR in 0.6 0.7 0.8 0.9 0.95; do
  OUT="eval_results/fastdllm_math/dparallel/thr${THR}"
  mkdir -p "$OUT"
  if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
    echo "---- thr=${THR} already has results, skipping ----"
    continue
  fi
  echo "================ dParallel | MATH-500 | fast_dllm thr=${THR} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset math --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold ${THR} \
    --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: dParallel MATH thr=${THR} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ dParallel MATH-500 sweep complete ================"
