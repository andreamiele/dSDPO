#!/bin/bash
#SBATCH --job-name=eval_185966ck2000_tsweep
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

# Fixed-step (low_confidence) GSM8K eval of run-185966's MID checkpoint-2000
# (SD-JSD WITHOUT trust-region teacher; preserved at checkpoints_keep/sd185966_ckpt2000),
# T in {64,128,256}, L=256, greedy, bs=8, 2 GPUs. Mirrors the 185251 ckpt-2000/ckpt-3736
# fixed-step sweeps so we can see if the no-trust-region mid checkpoint recovers
# 185251 ckpt-2000's good performance. Distinct output path (no fastdllm clash).

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd185966_ckpt2000
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

for T in 64 128 256; do
  OUT="eval_results/sd185966_ckpt2000/T${T}"
  mkdir -p "$OUT"
  echo "================ low_confidence | 185966_ckpt2000 | L=256 T=${T} (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --diffusion_steps $T \
    --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: 185966_ckpt2000 T=${T} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ 4-way fixed-step comparison ================"
python tsweep_185966_report.py
echo "185966 ckpt-2000 fixed-step T-sweep complete."
