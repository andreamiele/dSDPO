#!/bin/bash
# fast_dllm threshold sweep for the L=256 code self-distillation checkpoints (KodCode-trained,
# diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code_scicore_4gpu.yaml, pure naive SD:
# beta=0.0, sd_teacher_reg=none), evaluated on the held-out LiveCodeBench subset (never trained
# on -- release_v5, 150 problems, dataset/livecodebench_release_v5_subset.jsonl).
#
# Single canvas (gen_length=256, matches training canvas -- no cross-canvas sweep here, unlike
# run_code_sd_ckpt_L256train_eval.sh's HumanEval sweep) x full threshold grid (0.5-0.99), same
# grid as run_livecodebench_baseline_eval.sh so the two are directly comparable on one
# accuracy/NFE Pareto plot.
#
# IMPORTANT: reads from checkpoints_keep/, NOT the live training run's checkpoints/ dir. The
# first attempt at this eval (job 19470194) crashed mid-sweep: the training job's own
# save_total_limit=11 rotation deleted checkpoint-500 out from under the eval while it was still
# reading it (classic read/prune race between two concurrent jobs sharing the same checkpoint
# dir). checkpoint-500 itself did finish 6/7 thresholds first (only thr0.99 missing) before
# dying, but it's gone now and unrecoverable -- so this script covers {1000,1500,2000} only,
# snapshotted into checkpoints_keep/ once (immune to further training-side pruning), matching
# the "snapshot before eval" pattern already used elsewhere in this repo's HANDOFF.md history.
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job
# that hits the walltime can just be resubmitted.
#
# Usage:
#   ./run_livecodebench_sd_ckpt_L256train_eval.sh [gpu_id,gpu_id]
set -e
cd "$(dirname "$0")"

RUNDIR=/scicore/home/boguno0000/miele0000/dSDPO_artifacts/checkpoints_keep/sd_code_fastdllm_L256_naive_19409652
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))  # per-job unique, not fixed -- avoids EADDRINUSE when jobs co-locate on one node

if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(1000 1500 2000)  # 500 excluded: deleted by training's checkpoint rotation mid-sweep
                              # (see header comment); it separately has 6/7 thresholds done
                              # already under sd_code_fastdllm_L256_naive_19409652_ck500_L256/
CANVAS=256
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=thr
  local CKPT="$1" STEP="$2" THR="$3"
  local OUT="eval_results/fastdllm_code/${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} thr=${THR} already done, skipping ----"; return 0
  fi
  echo "================ LiveCodeBench | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset livecodebench --batch_size 4 --gen_length "$CANVAS" --block_length 32 \
    --remasking fast_dllm --threshold "$THR" \
    --model_path "$MODEL" --checkpoint_path "$CKPT" --output_dir "$OUT"
}

for STEP in "${CHECKPOINTS[@]}"; do
  CKPT_DIR="$RUNDIR/checkpoint-$STEP"
  if [ ! -d "$CKPT_DIR" ]; then
    echo "---- checkpoint-$STEP not found under $RUNDIR, skipping ----"; continue
  fi
  for THR in "${THRESHOLDS[@]}"; do
    run_eval "$CKPT_DIR" "$STEP" "$THR"
  done
done

echo "==== pass@1 / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/${RUN_NAME}_ck*_L${CANVAS}/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "LiveCodeBench SD-checkpoint sweep complete."
