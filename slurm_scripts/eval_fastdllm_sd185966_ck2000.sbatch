#!/bin/bash
#SBATCH --job-name=fastdllm_185966ck2000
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

# Fast-dLLM eval of the MID-TRAINING checkpoint-2000 from run 185966
# (SD-JSD WITHOUT trust-region teacher -- sd_teacher_reg: none ablation), preserved
# at checkpoints_keep/sd185966_ckpt2000. thr in {0.6,0.7,0.8,0.9}. GSM8K, L=256, greedy,
# bs=8, 2 GPUs, per-example NFE tracked. Distinct output label -> no clash with
# baseline/ckpt3736 fastdllm dirs.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd185966_ckpt2000
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

ls -la "$CKPT/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

for thr in 0.6 0.7 0.8 0.9; do
  OUT="eval_results/fastdllm/sd185966_ckpt2000/thr${thr}"
  mkdir -p "$OUT"
  echo "================ fast_dllm | sd185966_ckpt2000 | thr=${thr} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$thr" \
    --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir "$OUT"
done

echo "================ comparison ================"
python nfe_185966_report.py
echo "185966 ckpt-2000 fast_dllm eval complete."
