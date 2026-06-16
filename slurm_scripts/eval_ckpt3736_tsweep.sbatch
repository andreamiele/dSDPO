#!/bin/bash
#SBATCH --job-name=eval_ckpt3736_tsweep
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

# Fixed-step (low_confidence) GSM8K eval of the FINAL distilled checkpoint-3736,
# T in {64,128,256}, L=256, greedy, bs=8, 2 GPUs. Mirrors the existing ckpt-2000
# T-sweep (eval_results/sd185251_ckpt2000) so we can compare ckpt-2000 vs ckpt-3736
# head-to-head under identical decoding (isolating checkpoint, not the fast_dllm confounder).

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_test_2gpu_185251/checkpoint-3736
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

for T in 64 128 256; do
  OUT="eval_results/sd185251_ckpt3736/T${T}"
  mkdir -p "$OUT"
  echo "================ low_confidence | ckpt3736 | L=256 T=${T} (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --diffusion_steps $T \
    --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: ckpt3736 T=${T} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ 3-way comparison (baseline vs ckpt2000 vs ckpt3736) ================"
python tsweep_report.py

echo "ckpt3736 fixed-step T-sweep complete."
