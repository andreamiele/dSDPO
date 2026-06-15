#!/bin/bash
#SBATCH --job-name=eval_sd185251
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=10:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# GSM8K eval: base LLaDA-8B-Instruct (baseline, no distill/RL) vs the in-progress
# SD-JSD run 185251 @ checkpoint-2000.
# Greedy decoding (eval.py temperature=0.0 default, low_confidence remasking).
# Sweep diffusion steps T in {64,128,256} at generation length L=256, on 2 GPUs.
# Runs on ivi-cn033 (delta = the only node), where /nvmestore (ckpts + HF cache) is local.

cd ~/dSDPO/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

# Same HF cache the training run populated, so the base model loads from disk (no re-download)
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_test_2gpu_185251/checkpoint-2000
MODEL=GSAI-ML/LLaDA-8B-Instruct
NGPU=2
GEN_LENGTH=256
BLOCK=32
# Unique rendezvous port per job so a concurrent torchrun on the node can't collide
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

# run_eval <output-label> <checkpoint_path-or-empty>
run_eval () {
  local label="$1"
  local ckpt="$2"
  local ck=()
  [ -n "$ckpt" ] && ck=(--checkpoint_path "$ckpt")
  for T in 64 128 256; do
    local OUTDIR="eval_results/${label}/T${T}"
    mkdir -p "$OUTDIR"
    echo "================ Eval GSM8K | ${label} | L=${GEN_LENGTH} T=${T} (greedy) ================"
    torchrun --nproc_per_node $NGPU --master_port $MASTER_PORT \
      eval.py \
      --dataset gsm8k \
      --batch_size 8 \
      --gen_length $GEN_LENGTH \
      --block_length $BLOCK \
      --diffusion_steps $T \
      --model_path "$MODEL" \
      --output_dir "$OUTDIR" \
      "${ck[@]}"
    echo "---------------- accuracy: ${label} L=${GEN_LENGTH} T=${T} ----------------"
    python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUTDIR')"
  done
}

# 1) Baseline: base LLaDA-8B-Instruct, before any distillation/RL
run_eval "llada_instruct_baseline" ""

# 2) Trained SD-JSD run 185251 @ checkpoint-2000
run_eval "sd185251_ckpt2000" "$CKPT"

echo "All GSM8K evals (baseline + ckpt2000; L=${GEN_LENGTH}, T in 64/128/256) complete."
