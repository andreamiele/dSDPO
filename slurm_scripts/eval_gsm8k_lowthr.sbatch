#!/bin/bash
#SBATCH --job-name=eval_gsm8k_lowthr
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

# GSM8K low-thr extension in ONE 2-GPU job (sequential, <=2 GPUs), idempotent: extends the
# cheap-NFE end of the joint-plot Paretos (currently dParallel/186911-ck2000/186544-ck2000 start
# at thr 0.6-0.7). Adds thr {0.2,0.3,0.4,0.5} for:
#   dParallel (Zigeng)          -> eval_results/fastdllm/dparallel/thr*
#   186911 ck2000 (L128 robust) -> eval_results/fastdllm/sd186911_ckpt2000/thr*
#   186544 ck2000 (L128 strict) -> eval_results/fastdllm/sd186544_ckpt2000/thr*
# (report/plot glob all thr*). L=256 eval, fast_dllm, NFE tracked. Low thr commit aggressively
# (low NFE, possibly degraded -- esp. dParallel, ultra-low-entropy) -- expected.
set -e
cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

LLADA=GSAI-ML/LLaDA-8B-Instruct
DPAR=Zigeng/dParallel-LLaDA-8B-instruct
KEEP_911=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd186911_ckpt2000
KEEP_544=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd186544_ckpt2000
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

# Both keep copies already exist (these checkpoints were eval'd on GSM8K before).
ls "$KEEP_911/adapter_model.safetensors" >/dev/null || { echo "186911 ck2000 keep MISSING"; exit 1; }
ls "$KEEP_544/adapter_model.safetensors" >/dev/null || { echo "186544 ck2000 keep MISSING"; exit 1; }

run_eval () {  # $1=out  $2=model  $3=ckpt-arg-or-empty  $4=thr  $5=label
  local OUT="$1" MODEL="$2" CK="$3" THR="$4" LAB="$5"
  mkdir -p "$OUT"
  if ls "$OUT"/*_generations.json >/dev/null 2>&1; then
    echo "---- $LAB thr=$THR already done, skipping ----"; return 0
  fi
  echo "================ GSM8K | $LAB | thr=$THR | L=256 ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --output_dir "$OUT" $CK
  echo "---- accuracy: $LAB thr=$THR ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
}

for THR in 0.2 0.3 0.4 0.5; do
  run_eval "eval_results/fastdllm/dparallel/thr$THR"         "$DPAR"  ""                           "$THR" "dParallel"
  run_eval "eval_results/fastdllm/sd186911_ckpt2000/thr$THR" "$LLADA" "--checkpoint_path $KEEP_911" "$THR" "186911-ck2000"
  run_eval "eval_results/fastdllm/sd186544_ckpt2000/thr$THR" "$LLADA" "--checkpoint_path $KEEP_544" "$THR" "186544-ck2000"
done
echo "GSM8K low-thr sweep complete."
