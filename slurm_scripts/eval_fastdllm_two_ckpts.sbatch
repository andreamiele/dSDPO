#!/bin/bash
#SBATCH --job-name=eval_ckpt_sweep
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=16:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Single 2-GPU job that fast_dllm thr-sweeps TWO training checkpoints SEQUENTIALLY, so the eval
# pipeline never exceeds 2 GPUs at once (vs two separate --gres=gpu:2 jobs = up to 4). Params
# via --export:
#   RUN_NAME       : checkpoint dir name under checkpoints/ (shared by both ckpts)
#   CKPT_A / TAG_A : first  checkpoint step + its keep/output dir name (e.g. 1000 / sd186720_ckpt1000)
#   CKPT_B / TAG_B : second checkpoint step + its keep/output dir name (e.g. 2000 / sd186720_ckpt2000)
# For each (CKPT,TAG): copy the LoRA adapter to checkpoints_keep ON THE NODE (pruning-immune),
# then sweep thr {0.6,0.7,0.8,0.9,0.95}. Output -> eval_results/fastdllm/${TAG}/thr*. Idempotent
# (skips thresholds already done), so a crash-resubmit resumes where it left off.

set -e
RUN_NAME=${RUN_NAME:?must pass RUN_NAME via --export}
CKPT_A=${CKPT_A:?must pass CKPT_A via --export}
TAG_A=${TAG_A:?must pass TAG_A via --export}
CKPT_B=${CKPT_B:?must pass CKPT_B via --export}
TAG_B=${TAG_B:?must pass TAG_B via --export}

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

sweep_ckpt () {
  local CKPT_NUM="$1" TAG="$2"
  local SRC=/nvmestore/mjazbec/dSDPO/checkpoints/${RUN_NAME}/checkpoint-${CKPT_NUM}
  local KEEP=/nvmestore/mjazbec/dSDPO/checkpoints_keep/${TAG}
  if [ ! -f "$KEEP/adapter_model.safetensors" ]; then
    mkdir -p "$(dirname "$KEEP")"
    echo "Copying $SRC -> $KEEP"
    cp -r "$SRC" "$KEEP"
  fi
  ls -la "$KEEP/adapter_model.safetensors" || { echo "ADAPTER MISSING: $TAG"; exit 1; }
  for THR in ${THRS:-0.6 0.7 0.8 0.9 0.95}; do
    local OUT="eval_results/fastdllm/${TAG}/thr${THR}"
    mkdir -p "$OUT"
    # Idempotent: skip thresholds already done (e.g. on resubmit after a crash).
    if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
      echo "---- thr=${THR} already has results for ${TAG}, skipping ----"
      continue
    fi
    echo "================ fast_dllm | ${TAG} | thr=${THR} | L=256 (greedy) ================"
    torchrun --nproc_per_node 2 --master_port $PORT eval.py \
      --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
      --remasking fast_dllm --threshold ${THR} \
      --checkpoint_path "$KEEP" --model_path "$MODEL" --output_dir "$OUT"
    echo "---- accuracy: ${TAG} thr=${THR} ----"
    python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
  done
  echo "${TAG} fast_dllm sweep complete."
}

# Sequential -> at most one torchrun (2 GPUs) live at a time. Same master_port is safe because
# each torchrun fully exits before the next starts.
sweep_ckpt "$CKPT_A" "$TAG_A"
sweep_ckpt "$CKPT_B" "$TAG_B"
echo "BOTH sweeps complete: ${TAG_A}, ${TAG_B}."
