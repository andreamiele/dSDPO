#!/bin/bash
#SBATCH --job-name=eval_dparallel_entropy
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

# dParallel (Zigeng/dParallel-LLaDA-8B-instruct) GSM8K eval with its NATIVE entropy-threshold
# decoder (arXiv:2509.26488 §5.1): commit masked tokens whose predictive entropy < tau (nats),
# argmin-entropy fallback. tau in {0.3, 0.5, 0.7, 1.0} (paper uses 0.45/0.5 for GSM8K; lower tau
# = more conservative/higher NFE, higher tau = more aggressive). Same harness/prompt/NFE counting
# as the confidence sweep, so the two dParallel curves are directly comparable. L=256, block=32,
# greedy, bs=8, 2 GPUs. Full model reused from node-local NVMe (HF_HOME).

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

for TAU in 0.3 0.5 0.7 1.0; do
  OUT="eval_results/fastdllm/dparallel_entropy/thr${TAU}"
  mkdir -p "$OUT"
  echo "================ dParallel | entropy-threshold tau=${TAU} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm_entropy --threshold ${TAU} \
    --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: dParallel entropy tau=${TAU} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ dParallel entropy sweep complete ================"
