#!/bin/bash
#SBATCH --job-name=eval_math_ckpt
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

# MATH-500 fast_dllm thr-sweep of ONE distilled checkpoint. Params via --export:
#   RUN_NAME : checkpoint dir under checkpoints/ (e.g. sd_gsm8k_fastdllm_L128robust_186911)
#   CKPT     : checkpoint step (e.g. 2000)
#   TAG      : keep + output dir name (e.g. sd186911_ckpt2000)
#   THRS     : optional space-separated thresholds (default 0.6 0.7 0.8 0.9 0.95)
# Output -> eval_results/fastdllm_math/${TAG}/thr* (same subtree as the base/dParallel MATH runs,
# no clash). Idempotent. is_equiv grading. gen_len 256, block 32, greedy, bs 8, 2 GPUs, NFE tracked.
set -e
RUN_NAME=${RUN_NAME:?must pass RUN_NAME via --export}
CKPT=${CKPT:?must pass CKPT via --export}
TAG=${TAG:?must pass TAG via --export}

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

SRC=/nvmestore/mjazbec/dSDPO/checkpoints/${RUN_NAME}/checkpoint-${CKPT}
KEEP=/nvmestore/mjazbec/dSDPO/checkpoints_keep/${TAG}
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

if [ ! -f "$KEEP/adapter_model.safetensors" ]; then
  mkdir -p "$(dirname "$KEEP")"
  echo "Copying $SRC -> $KEEP"
  cp -r "$SRC" "$KEEP"
fi
ls -la "$KEEP/adapter_model.safetensors" || { echo "ADAPTER MISSING: $TAG"; exit 1; }

for THR in ${THRS:-0.6 0.7 0.8 0.9 0.95}; do
  OUT="eval_results/fastdllm_math/${TAG}/thr${THR}"
  mkdir -p "$OUT"
  if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
    echo "---- thr=${THR} already has results, skipping ----"; continue
  fi
  echo "================ MATH-500 fast_dllm | ${TAG} | thr=${THR} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset math --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold ${THR} \
    --checkpoint_path "$KEEP" --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: ${TAG} thr=${THR} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done
echo "MATH-500 ${TAG} sweep complete."
