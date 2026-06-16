#!/bin/bash
#SBATCH --job-name=fastdllm_base_lowthr
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Extend the baseline Fast-dLLM frontier to the cheap end: thr {0.1,0.2,0.3}
# (very aggressive commit -> very low NFE) to complete the Pareto front.
# baseline LLaDA-8B-Instruct, GSM8K, L=256, greedy, bs=8, 2 GPUs, NFE tracked.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

for thr in 0.1 0.2 0.3; do
  OUT="eval_results/fastdllm/baseline/thr${thr}"
  mkdir -p "$OUT"
  echo "================ fast_dllm | baseline | thr=${thr} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$thr" \
    --model_path "$MODEL" --output_dir "$OUT"
done

echo "================ accuracy + NFE summary ================"
python nfe_sweep_report.py
echo "Baseline low-threshold fast_dllm eval complete."
