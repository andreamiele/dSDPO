#!/bin/bash
#SBATCH --job-name=eval_math_sd187566
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# MATH-500 eval of the L=256/MATH self-distill run (187566) -- the run that tests "match canvas
# to task -> no length collapse". Evals the two Pareto endpoints in ONE 2-GPU job (sequential,
# <=2 GPUs), idempotent, full threshold grid so they drop into the existing MATH plot alongside
# base / 186911-ck{1000,2000} / 185966-ck2000 / dParallel:
#   checkpoint-2000 (epoch ~0.53, moderate compression)  -> sd187566_ckpt2000/thr*
#   checkpoint-3000 (epoch ~0.80, most NFE-compressed)    -> sd187566_ckpt3000/thr*
# Snapshots both adapters to checkpoints_keep FIRST (the live training dir has save_total_limit=6;
# copying freezes them and decouples eval from the still-running job). is_equiv grading, L=256.
set -e
cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

LLADA=GSAI-ML/LLaDA-8B-Instruct
RUNDIR=/nvmestore/mjazbec/dSDPO/checkpoints/sd_math_fastdllm_L256_187566
KEEP_2K=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd187566_ckpt2000
KEEP_3K=/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd187566_ckpt3000
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

# Snapshot both checkpoints from the live (still-training) run dir -> keep, before save_total_limit prunes.
for pair in "$RUNDIR/checkpoint-2000:$KEEP_2K" "$RUNDIR/checkpoint-3000:$KEEP_3K"; do
  SRC=${pair%%:*}; DST=${pair##*:}
  if [ ! -f "$DST/adapter_model.safetensors" ]; then
    [ -f "$SRC/adapter_model.safetensors" ] || { echo "SRC MISSING: $SRC"; exit 1; }
    mkdir -p "$(dirname "$DST")"; echo "Snapshotting $SRC -> $DST"; cp -r "$SRC" "$DST"
  fi
done

run_eval () {  # $1=out  $2=model  $3=ckpt-arg  $4=thr  $5=label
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

for THR in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 0.95 0.99; do
  run_eval "eval_results/fastdllm_math/sd187566_ckpt2000/thr$THR" "$LLADA" "--checkpoint_path $KEEP_2K" "$THR" "187566-ck2000"
  run_eval "eval_results/fastdllm_math/sd187566_ckpt3000/thr$THR" "$LLADA" "--checkpoint_path $KEEP_3K" "$THR" "187566-ck3000"
done
echo "MATH-500 sd187566 (ck2000+ck3000) sweep complete."
