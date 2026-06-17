#!/bin/bash
#SBATCH --job-name=eval_186544_ckpt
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

# Fast-dLLM threshold sweep of a fast_dllm-TRAINED checkpoint (run 186544), to track
# whether training with fast_dllm rollouts beats the low_confidence-trained 185966 under
# the SAME fast_dllm eval decoder. CKPT_NUM is passed via --export (e.g. 1000, 2000).
# Copies the checkpoint to checkpoints_keep ON THE NODE first (immune to save_total_limit
# pruning), then sweeps thr {0.6,0.7,0.8,0.9,0.95}. Output keyed by ckpt num -> no clashes.

set -e
CKPT_NUM=${CKPT_NUM:?must pass CKPT_NUM via --export=ALL,CKPT_NUM=NNNN}

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

SRC=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_fastdllm_2gpu_186544/checkpoint-${CKPT_NUM}
KEEP=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd186544_ckpt${CKPT_NUM}
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

# Preserve the checkpoint (LoRA adapter) before save_total_limit can prune it.
if [ ! -f "$KEEP/adapter_model.safetensors" ]; then
  mkdir -p "$(dirname "$KEEP")"
  echo "Copying $SRC -> $KEEP"
  cp -r "$SRC" "$KEEP"
fi
ls -la "$KEEP/adapter_model.safetensors" || { echo "ADAPTER MISSING for ckpt-${CKPT_NUM}"; exit 1; }

for THR in 0.6 0.7 0.8 0.9 0.95; do
  OUT="eval_results/fastdllm/sd186544_ckpt${CKPT_NUM}/thr${THR}"
  mkdir -p "$OUT"
  echo "================ fast_dllm | 186544 ckpt-${CKPT_NUM} | thr=${THR} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold ${THR} \
    --checkpoint_path "$KEEP" --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: 186544 ckpt-${CKPT_NUM} thr=${THR} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ 186544 ckpt-${CKPT_NUM} vs 185966 ckpt-2000 ================"
python sd186544_report.py
echo "186544 ckpt-${CKPT_NUM} fast_dllm sweep complete."
