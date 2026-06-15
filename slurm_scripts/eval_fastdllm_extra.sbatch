#!/bin/bash
#SBATCH --job-name=fastdllm_extra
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

# Extra Fast-dLLM points to complete both frontiers (GSM8K, L=256, greedy, bs=8, 2 GPUs):
#   distilled ckpt-3736 @ thr 0.99   (does pushing even higher recover accuracy?)
#   baseline            @ thr 0.4, 0.5, 0.9  (cheaper low-thr points + the missing 0.9)
# Per-example NFE tracked.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_test_2gpu_185251/checkpoint-3736
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

run () {  # <label> <checkpoint_path-or-empty> <thres>
  local label="$1" ckpt="$2" thr="$3"
  local ck=(); [ -n "$ckpt" ] && ck=(--checkpoint_path "$ckpt")
  local OUT="eval_results/fastdllm/${label}/thr${thr}"
  mkdir -p "$OUT"
  echo "================ fast_dllm | ${label} | thr=${thr} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$thr" \
    --model_path "$MODEL" --output_dir "$OUT" "${ck[@]}"
}

run ckpt3736 "$CKPT" 0.99
run baseline ""      0.4
run baseline ""      0.5
run baseline ""      0.9

echo "================ accuracy + NFE summary ================"
python nfe_sweep_report.py

echo "Extra fast_dllm eval complete."
