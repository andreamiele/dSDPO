#!/bin/bash
# Runs the ESPO countdown paper-match (fixed-step low_confidence) sanity check on scicore, all
# 3 canvases in one job: eval/run_countdown_espo_paper_match_L128_low_confidence_eval.sh,
# _L256_..., _L512_... . Each is a single fixed-step decode (no threshold sweep), so all three
# together are cheap relative to the fast_dllm baseline/SD sweeps.
#
# Purpose: run_countdown_espo_baseline_eval.sh (fast_dllm confidence-threshold decode) tops out
# around 57-61% accuracy even at thr=0.99, well under the ~80% Countdown number the ESPO paper
# reports. The same gap was already confirmed on GDSD (74.6% fast_dllm vs 80.1% under this exact
# fixed-step low_confidence protocol, much closer to GDSD's own paper number) -- see
# run_countdown_gdsd_paper_match_L128_low_confidence_eval.sh's header. This job reproduces that
# same paper-style protocol against the ESPO checkpoint to check whether the ESPO gap is the same
# decode-protocol artifact rather than something wrong with the checkpoint/merge.
#
# PRECONDITION: the merged ESPO base checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada.
#
# Idempotent: each underlying script skips its run if already done, so resubmitting after a
# partial completion (e.g. hitting walltime) just picks up where it left off.
#SBATCH --job-name=eval_countdown_espo_paper_match
#SBATCH --partition=a100
#SBATCH --time=12:00:00
#SBATCH --qos=a100-1day
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=shijian.xu@unibas.ch

module load CUDA/13.3
nvcc --version

cd ~/dSDPO/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_countdown_espo_paper_match_L128_low_confidence_eval.sh "${GPU_LIST:-0,1}"
bash run_countdown_espo_paper_match_L256_low_confidence_eval.sh "${GPU_LIST:-0,1}"
bash run_countdown_espo_paper_match_L512_low_confidence_eval.sh "${GPU_LIST:-0,1}"
