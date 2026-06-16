#!/bin/bash
#SBATCH --job-name=fastdllm_extra_base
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

# Baselines-only remainder of the extra Fast-dLLM sweep (distilled thr0.99 already done):
# baseline LLaDA-8B-Instruct @ thr 0.4, 0.5, 0.9. GSM8K, L=256, greedy, bs=8, 2 GPUs.
# Submit with a dependency so it queues behind the low_confidence T-sweep, e.g.:
#   sbatch --dependency=afterany:186073 slurm_scripts/eval_fastdllm_extra_baselines.sbatch

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

run () {  # <thres>
  local thr="$1"
  local OUT="eval_results/fastdllm/baseline/thr${thr}"
  mkdir -p "$OUT"
  echo "================ fast_dllm | baseline | thr=${thr} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$thr" \
    --model_path "$MODEL" --output_dir "$OUT"
}

run 0.4
run 0.5
run 0.9

echo "================ accuracy + NFE summary ================"
python nfe_sweep_report.py
echo "Baseline extra fast_dllm eval complete."
