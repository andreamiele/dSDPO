#!/bin/bash
#SBATCH --job-name=eval_math_lowthr2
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

# MATH-500 extra thresholds in ONE 2-GPU job (sequential, <=2 GPUs), idempotent:
#   base LLaDA-8B-Instruct      : thr {0.1, 0.2}
#   dParallel (Zigeng)          : thr {0.1, 0.2, 0.99}
#   186911 ck2000 (L128 robust) : thr {0.1, 0.2}
# Extends the ultra-cheap (thr 0.1/0.2) end + dParallel's high end. Output -> existing
# eval_results/fastdllm_math/{baseline,dparallel,sd186911_ckpt2000}/thr* dirs (report/plot glob
# all thr*). is_equiv grading, L=256. thr 0.1/0.2 commit almost everything immediately (near-zero
# NFE, likely low quality, esp. dParallel which is ultra-low-entropy) -- expected.
set -e
cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

LLADA=GSAI-ML/LLaDA-8B-Instruct
DPAR=Zigeng/dParallel-LLaDA-8B-instruct
KEEP=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd186911_ckpt2000
SRC=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_fastdllm_L128robust_186911/checkpoint-2000
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

if [ ! -f "$KEEP/adapter_model.safetensors" ]; then
  mkdir -p "$(dirname "$KEEP")"; echo "Copying $SRC -> $KEEP"; cp -r "$SRC" "$KEEP"
fi

run_eval () {  # $1=out  $2=model  $3=ckpt-arg-or-empty  $4=thr  $5=label
  local OUT="$1" MODEL="$2" CK="$3" THR="$4" LAB="$5"
  mkdir -p "$OUT"
  if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
    echo "---- $LAB thr=$THR already done, skipping ----"; return 0
  fi
  echo "================ MATH-500 | $LAB | thr=$THR | L=256 ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset math --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --output_dir "$OUT" $CK
  echo "---- accuracy: $LAB thr=$THR ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
}

for THR in 0.1 0.2; do
  run_eval "eval_results/fastdllm_math/baseline/thr$THR"          "$LLADA" ""                         "$THR" "base"
  run_eval "eval_results/fastdllm_math/dparallel/thr$THR"         "$DPAR"  ""                         "$THR" "dParallel"
  run_eval "eval_results/fastdllm_math/sd186911_ckpt2000/thr$THR" "$LLADA" "--checkpoint_path $KEEP"  "$THR" "186911-ck2000"
done
# dParallel also at high end 0.99
run_eval "eval_results/fastdllm_math/dparallel/thr0.99"          "$DPAR"  ""                          "0.99" "dParallel"
echo "MATH-500 low-thr2 sweep complete."
