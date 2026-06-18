#!/bin/bash
#SBATCH --job-name=eval_math_sweep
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

# MATH-500 fast_dllm thr-sweep. For each thr in {0.6,0.7,0.8,0.9,0.95}, eval BOTH:
#   - the distilled 186911 (L=128 robust) checkpoint-1000  (--checkpoint_path KEEP)
#   - the base LLaDA-8B-Instruct                           (no --checkpoint_path)
# Separate output dirs => no path clash. Idempotent (skips dirs already done). One 2-GPU job,
# all torchruns sequential so the eval pipeline uses at most 2 GPUs at once. MATH-500 is scored
# with is_equiv (parse_and_get_acc auto-dispatches on the "math_" filename prefix).
set -e
cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

MODEL=GSAI-ML/LLaDA-8B-Instruct
RUN_NAME=sd_gsm8k_fastdllm_L128robust_186911
CKPT=1000
KEEP=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd186911_ckpt1000
SRC=/nvmestore/mjazbec/dSDPO/checkpoints/${RUN_NAME}/checkpoint-${CKPT}
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

# Distilled adapter should already be on the node (the GSM8K eval 187005 copied it), but be safe.
if [ ! -f "$KEEP/adapter_model.safetensors" ]; then
  mkdir -p "$(dirname "$KEEP")"
  echo "Copying $SRC -> $KEEP"
  cp -r "$SRC" "$KEEP"
fi
ls -la "$KEEP/adapter_model.safetensors" || { echo "ADAPTER MISSING"; exit 1; }

run_eval () {  # $1=output_dir  $2=checkpoint-arg-or-empty  $3=label
  local OUT="$1" CKARG="$2" LAB="$3"
  mkdir -p "$OUT"
  if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
    echo "---- $LAB already has results, skipping ----"; return 0
  fi
  echo "================ MATH-500 fast_dllm | $LAB | thr=${THR} ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset math --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold ${THR} \
    --model_path "$MODEL" --output_dir "$OUT" $CKARG
  echo "---- accuracy: $LAB ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
}

for THR in 0.6 0.7 0.8 0.9 0.95; do
  run_eval "eval_results/fastdllm_math/sd186911_ckpt1000/thr${THR}" "--checkpoint_path $KEEP" "186911 ck1000 thr${THR}"
  run_eval "eval_results/fastdllm_math/baseline/thr${THR}"          ""                        "base thr${THR}"
done
echo "MATH-500 base-vs-186911-ck1000 sweep complete."
