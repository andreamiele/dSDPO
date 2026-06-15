#!/bin/bash
#SBATCH --job-name=evalckpt_185251
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=14:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# GSM8K eval, DISTILLED checkpoint only (SD-JSD run 185251 @ checkpoint-2000).
# Companion to the baseline passes from job 185549 (baseline T64/128/256 already on disk).
# Greedy decoding (eval.py temperature=0.0 default). L=256, T in {64,128,256}, 2 GPUs.
# Longer 14h limit because T256 ~= 4-5h/pass (the 10h job 185549 was too short for all 6).

cd ~/dSDPO/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_test_2gpu_185251/checkpoint-2000
MODEL=GSAI-ML/LLaDA-8B-Instruct
NGPU=2
GEN_LENGTH=256
BLOCK=32
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

for T in 64 128 256; do
  OUTDIR="eval_results/sd185251_ckpt2000/T${T}"
  mkdir -p "$OUTDIR"
  echo "================ Eval GSM8K | sd185251_ckpt2000 | L=${GEN_LENGTH} T=${T} (greedy) ================"
  torchrun --nproc_per_node $NGPU --master_port $MASTER_PORT \
    eval.py \
    --dataset gsm8k \
    --batch_size 8 \
    --gen_length $GEN_LENGTH \
    --block_length $BLOCK \
    --diffusion_steps $T \
    --checkpoint_path "$CKPT" \
    --model_path "$MODEL" \
    --output_dir "$OUTDIR"
  echo "---------------- accuracy: sd185251_ckpt2000 L=${GEN_LENGTH} T=${T} ----------------"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUTDIR')"
done

echo "All ckpt-2000 GSM8K evals (L=${GEN_LENGTH}, T in 64/128/256) complete."
