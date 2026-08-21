#!/bin/bash
# fast_dllm threshold sweep for the length-graded code self-distillation checkpoints (trained on
# KodCode via diffu-grpo/slurm_scripts/self_distill_fastdllm_L256_code_lengrade_target160.yaml /
# dsdpo_fast_sd_code_lengrade_target160_L256.sbatch, L=256 canvas, sd_length_penalty=1.0,
# sd_length_target=160 -- the ONLY change vs the naive run this is a length-graded variant of),
# evaluated on the held-out LiveCodeBench subset (release_v5, dataset/livecodebench_release_v5_
# subset.jsonl -- 516 problems as of the "expand cache" commit, never trained on). This is the
# LiveCodeBench companion to run_mbpp_sd_lengrade_target160_ckpt_L256train_eval.sh /
# run_humaneval_sd_lengrade_target160_ckpt_L256train_eval.sh -- same checkpoints, same RUNDIR,
# third held-out benchmark.
#
# Cross-canvas: each checkpoint is evaluated separately at gen_length 128, 256, AND 512
# (block_length=32 throughout -- 4/8/16 blocks respectively), same convention as the MBPP/
# HumanEval length-graded sweeps: this run was trained at L=256, so 128/512 test whether it
# generalizes to a shorter/longer canvas than it saw in training. Output dirs are kept separate
# per canvas (livecodebench_<run>_ck<step>_L<canvas>/thr<thr>/) so none of the three collide.
#
# Directory naming is prefixed with "livecodebench_" (unlike HumanEval's eval of this same run,
# which uses the bare, unprefixed sd_code_fastdllm_L256_lengrade_target160_19562328_ck.../
# directories) because LiveCodeBench's aggregate_results() call (unlike MBPP/HumanEval's
# task-substring-filtered wrapper) treats every *_generations.json in a directory as belonging to
# one task -- reusing HumanEval's unprefixed directories here would mix HumanEval and
# LiveCodeBench generations in the same thr<n>/ dir and break aggregation for both. Same
# "task-prefixed directory" pattern MBPP already uses for its own dirs of this run, for the same
# collision-avoidance reason.
#
# Base model is the plain instruct checkpoint (GSAI-ML/LLaDA-8B-Instruct) + LoRA adapter.
#
# Checkpoint list: only checkpoint-2000 and checkpoint-2500 are actually left on disk under
# RUNDIR as of this writing -- 500/1000/1500/3000/3500 have since been pruned by the training
# job's save_total_limit rotation (matches the "checkpoints get pruned over time" pattern already
# seen in run_mbpp_sd_lengrade_target160_ckpt_L256train_eval.sh's header, just further along
# here). The per-checkpoint existence check below would skip the missing ones anyway, but the
# list is trimmed to what's confirmed present to avoid implying a broader sweep than what this
# job will actually run. Extend CHECKPOINTS if more checkpoints land later.
#
# tiktoken note: parser_json.aggregate_results() (used in the summary block below) calls
# tiktoken.get_encoding("cl100k_base"), which needs to download that encoding on first use unless
# already cached -- scicore compute nodes have no internet access. This has worked without an
# explicit TIKTOKEN_CACHE_DIR for the MBPP/HumanEval sweeps of this same account, implying the
# encoding is already cached under this account's default location ($HOME/.cache/tiktoken, shared
# between login and compute nodes) -- but if this job's summary step fails with a tiktoken
# connection error, prime the cache from a login node first (`python3 -c "import tiktoken;
# tiktoken.get_encoding('cl100k_base')"`) or set TIKTOKEN_CACHE_DIR to a pre-populated directory.
#
# Idempotent: skips any thr dir that already has NUM_GPUS *_generations.json files, so a job that
# hits the walltime can just be resubmitted -- it picks up where it left off (same pattern as
# every other ckpt-sweep script in this repo).
#
# Usage:
#   ./run_livecodebench_sd_lengrade_target160_ckpt_L256train_eval.sh [gpu_id,gpu_id]
# RUNDIR is hardcoded to where this specific run's checkpoints actually live on scicore.
set -e
cd "$(dirname "$0")"

RUNDIR=/scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_lengrade_target160_19562328
RUN_NAME=$(basename "$RUNDIR")
GPU_LIST=${1:-0,1}
NUM_GPUS=$(( $(grep -o "," <<< "$GPU_LIST" | wc -l) + 1 ))
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))  # per-job unique, not fixed -- avoids EADDRINUSE when jobs co-locate on one node

# Only pin CUDA_VISIBLE_DEVICES for local workstation runs, where you're manually picking free GPU
# ids. Under SLURM, --gres=gpu already restricts/manages this job's GPU visibility -- clobbering it
# with a hardcoded/passed-in device list can point the job at GPUs allocated to someone else's job.
if [ -n "$SLURM_JOB_ID" ]; then
  CVD_ASSIGN=()
else
  CVD_ASSIGN=("CUDA_VISIBLE_DEVICES=$GPU_LIST")
fi

MODEL=GSAI-ML/LLaDA-8B-Instruct
CHECKPOINTS=(2000 2500)  # only these two survive on disk under RUNDIR; see header note
CANVASES=(128 256 512)
THRESHOLDS=(0.5 0.6 0.7 0.8 0.9 0.95 0.99)

if [ ! -d "$RUNDIR" ]; then
  echo "RUNDIR not found: $RUNDIR"
  exit 1
fi

run_eval () {  # $1=ckpt_dir  $2=ckpt_step  $3=canvas  $4=thr
  local CKPT="$1" STEP="$2" CANVAS="$3" THR="$4"
  local OUT="eval_results/fastdllm_code/livecodebench_${RUN_NAME}_ck${STEP}_L${CANVAS}/thr${THR}"
  mkdir -p "$OUT"
  if [ "$(ls "$OUT"/*_generations.json 2>/dev/null | wc -l)" -eq "$NUM_GPUS" ]; then
    echo "---- ck${STEP} L=${CANVAS} thr=${THR} already done, skipping ----"; return 0
  fi
  # Larger canvas -> larger per-sample activation footprint; same BS=4-at->256 precedent as
  # run_livecodebench_sd_ck2000_crosscanvas_eval.sh (the naive run's own LCB cross-canvas sweep).
  local BS=8
  [ "$CANVAS" -gt 256 ] && BS=4
  echo "================ LiveCodeBench | ${RUN_NAME} ck${STEP} | thr=${THR} | L=${CANVAS} ================"
  "${CVD_ASSIGN[@]}" torchrun --nproc_per_node $NUM_GPUS --master_port $MASTER_PORT eval.py \
    --dataset livecodebench --batch_size "$BS" --gen_length "$CANVAS" --block_length 32 \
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

echo "==== pass@1 / NFE summary ===="
python3 - <<PYEOF
import glob, json
import numpy as np
from parser_json import aggregate_results

for d in sorted(glob.glob("eval_results/fastdllm_code/livecodebench_${RUN_NAME}_ck*_L*/thr*")):
    files = glob.glob(f"{d}/*_generations.json")
    if not files:
        continue
    nfes = [g["nfe"] for fp in files for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    nfe = float(np.mean(nfes)) if nfes else None
    print(f"--- {d}  (mean NFE={nfe:.1f}) ---" if nfe else f"--- {d} ---")
    aggregate_results(directory=d)
PYEOF
echo "LiveCodeBench ${RUN_NAME} eval complete."
