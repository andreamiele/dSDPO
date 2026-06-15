#!/bin/bash
#SBATCH --job-name=fastdllm_sweep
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

# Fast-dLLM confidence-threshold decoding sweep on GSM8K (greedy, L=256, 2 GPUs).
# thres in {0.6,0.7,0.8,0.9} x {baseline LLaDA-8B-Instruct, SD-JSD ckpt-2000}.
# Per-example NFE (denoising steps) is tracked and saved by eval.py.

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

# Interleave by threshold so matched base/ckpt pairs complete together
for thr in 0.6 0.7 0.8 0.9; do
  run baseline ""      "$thr"
  run ckpt3736 "$CKPT" "$thr"
done

echo "================ accuracy + NFE summary ================"
python nfe_sweep_report.py

echo "All fast_dllm sweep evals complete."
