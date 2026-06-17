#!/bin/bash
#SBATCH --job-name=eval_highthr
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

# High-confidence-threshold fast_dllm evals to extend the curves into the conservative /
# high-NFE regime (the very confident fast_dllm-trained checkpoints land at low NFE even at
# thr0.95, so we push to 0.99/0.995 to reach where 185966 hits 72-75%). thr0.999 was dropped:
# at 0.999 almost nothing clears the bar so the argmax fallback dominates -> ~1 token/step,
# near-fixed-step (~256 NFE), ~10x slower (161 s/batch) and overshoots the NFE region of
# interest (the fixed-step T-sweep already gives that ceiling). Checkpoints already preserved.
#   185966 ck2000           : thr 0.995
#   186544 ck2000 (fastdllm): thr 0.99, 0.995
#   186544 ck1000 (fastdllm): thr 0.99, 0.995

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))
KEEP=/nvmestore/mjazbec/dSDPO/checkpoints_keep

# (checkpoint_name threshold) pairs
PAIRS=(
  "sd185966_ckpt2000 0.995"
  "sd186544_ckpt2000 0.99"
  "sd186544_ckpt2000 0.995"
  "sd186544_ckpt1000 0.99"
  "sd186544_ckpt1000 0.995"
)

for pair in "${PAIRS[@]}"; do
  set -- $pair
  CKPT_NAME=$1; THR=$2
  CKPT="$KEEP/$CKPT_NAME"
  OUT="eval_results/fastdllm/${CKPT_NAME}/thr${THR}"
  mkdir -p "$OUT"
  ls "$CKPT/adapter_model.safetensors" >/dev/null || { echo "ADAPTER MISSING: $CKPT"; continue; }
  echo "================ fast_dllm | ${CKPT_NAME} | thr=${THR} | L=256 (greedy) ================"
  torchrun --nproc_per_node 2 --master_port $PORT eval.py \
    --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
    --remasking fast_dllm --threshold ${THR} \
    --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir "$OUT"
  echo "---- accuracy: ${CKPT_NAME} thr=${THR} ----"
  python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"
done

echo "================ updated 186544 vs 185966 table ================"
python sd186544_report.py
echo "high-threshold sweep complete."
