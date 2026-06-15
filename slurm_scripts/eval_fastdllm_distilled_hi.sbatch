#!/bin/bash
#SBATCH --job-name=fastdllm_distilled_hi
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Distilled (ckpt-3736) only, Fast-dLLM at HIGH thresholds {0.9, 0.95} on GSM8K.
# The distilled model is over-confident at low thresholds (capped accuracy, tiny NFE);
# higher thresholds make it more conservative -> recover accuracy at higher NFE.
# Greedy, L=256, bs=8, 2 GPUs, per-example NFE tracked.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_test_2gpu_185251/checkpoint-3736
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

for thr in 0.9 0.95; do
  OUT="eval_results/fastdllm/ckpt3736/thr${thr}"
  mkdir -p "$OUT"
  echo "================ fast_dllm | ckpt3736 | thr=${thr} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$thr" \
    --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir "$OUT"
done

echo "================ accuracy + NFE summary ================"
python nfe_sweep_report.py

echo "Distilled high-threshold fast_dllm eval complete."
