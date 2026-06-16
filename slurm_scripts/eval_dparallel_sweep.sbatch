#!/bin/bash
#SBATCH --job-name=eval_dparallel_sweep
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) GSM8K eval under OUR harness with the SAME
# confidence-threshold (fast_dllm) decoder as our distilled model + baseline -> apples-to-apples
# accuracy-vs-NFE Pareto. thr in {0.7, 0.8, 0.9, 0.95}: dParallel is ultra-low-entropy, so low
# confidence thresholds (e.g. 0.5) commit far too aggressively and degenerate (smoke 186567:
# thr0.5 -> NFE 21, repetition, 27%); higher thresholds are the representative regime here.
# L=256, block=32, greedy, bs=8, 2 GPUs, NFE tracked.
# Full model lives on node-local NVMe (HF_HOME), reused from the smoke job's download.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

for THR in 0.7 0.8 0.9 0.95; do
  OUT="eval_results/fastdllm/dparallel/thr${THR}"
  mkdir -p "$OUT"
  echo "================ dParallel | fast_dllm thr=${THR} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold ${THR} \
    --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: dParallel thr=${THR} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ dParallel sweep complete ================"
