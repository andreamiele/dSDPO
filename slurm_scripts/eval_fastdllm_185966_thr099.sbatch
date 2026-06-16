#!/bin/bash
#SBATCH --job-name=fastdllm_185966_thr099
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Extend the 185966 ck2000 (no-trust-region MID) Fast-dLLM frontier with thr=0.99
# (the high-accuracy / high-NFE ceiling of the distilled Pareto curve).
# GSM8K, L=256, greedy, bs=8, 2 GPUs, NFE tracked. Distinct output dir (thr0.99).

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd185966_ckpt2000
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))
OUT="eval_results/fastdllm/sd185966_ckpt2000/thr0.99"
mkdir -p "$OUT"

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

echo "================ fast_dllm | sd185966_ckpt2000 | thr=0.99 | L=256 (greedy) ================"
torchrun --nproc_per_node 2 --master_port $PORT eval.py \
  --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
  --remasking fast_dllm --threshold 0.99 \
  --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir "$OUT"

echo "================ comparison ================"
python nfe_185966_report.py
echo "185966 ck2000 thr=0.99 eval complete."
