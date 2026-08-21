#!/bin/bash
# fast_dllm threshold sweep for self-distilled LoRA checkpoints from the countdown GDSD SD run
# (diffu-grpo/slurm_scripts/self_distill_fastdllm_countdown_gdsd.yaml /
# self_distill_fastdllm_countdown_gdsd_local.sh), evaluated on top of the SAME base checkpoint
# (diffusion-reasoning/gdsd_countdown_llada) the LoRA adapter was trained from.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same as
# run_countdown_gdsd_sd_ckpt_L256_eval.sh does for the L=256-trained run. This run
# (sd_countdown_gdsd_fastdllm_20260821_131637) was trained at L=128, so the 256/512 runs test
# whether it generalizes to a longer canvas than it saw in training, not just its native length.
# Output dirs are kept separate per canvas (..._ck<step>_L<canvas>/thr<thr>/) so none of the
# three collide, and are directly comparable to the same-named series in
# eval/plots_fastdllm_countdown.ipynb.
#
# This is a RETRAIN of sd_countdown_gdsd_fastdllm_20260723_212503 (same recipe, config extended
# to max_steps=4000/save_steps=500) specifically to reach checkpoint-2500 and beyond, which the
# earlier run never had. checkpoint-3000/3500/4000 also exist under this new run -- not swept
# here since only 500-2500 were requested, but trivial to add to CHECKPOINTS below later.
#
# Usage:
#   ./run_countdown_gdsd_sd_ckpt_eval.sh [run_name] [gpu_id,gpu_id]
# Defaults to sd_countdown_gdsd_fastdllm_20260821_131637 and GPUs 0,1.
set -e
cd "$(dirname "$0")"

RUN_NAME=${1:-sd_countdown_gdsd_fastdllm_20260821_131637}
GPU_LIST=${2:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=29714

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs, where you're manually picking free
# GPU ids. Under SLURM, --gres=gpu already restricts/manages this job's GPU visibility -- clobbering
# it with a hardcoded/passed-in device list can point the job at GPUs allocated to someone else's
# job (same convention as slurm_scripts/eval_dparallel_sweep.sbatch, which sets no
# CUDA_VISIBLE_DEVICES at all). $GPU_LIST is still used for NUM_GPUS's count either way.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

RUNDIR=../diffu-grpo/checkpoints/$RUN_NAME
MODEL=diffusion-reasoning/gdsd_countdown_llada
CHECKPOINTS=(500 1000 1500 2000 2500)  # all present under RUNDIR (which also has 3000/3500/4000,
                                        # not swept here -- see header note)
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  echo "(if the checkpoints live on a different machine, copy diffu-grpo/checkpoints/$RUN_NAME here first, or edit RUNDIR)"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_countdown/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ Countdown | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  env "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset countdown --batch_size 8 --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for STEP in "${CHECKPOINTS[@]}"; do
  CKPT_DIR="$RUNDIR/checkpoint-$STEP"
  if [ ! -d "$CKPT_DIR" ]; then
    echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
  fi
  for CANVAS in "${CANVASES[@]}"; do
    for THR in "${THRESHOLDS[@]}"; do
      run_eval "$CKPT_DIR" "$STEP" "$CANVAS" "$THR"
    done
  done
done

echo "==== accuracy / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parse_and_get_acc import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_countdown/${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "Countdown ${RUN_NAME} eval complete."
