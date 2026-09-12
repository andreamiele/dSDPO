#!/bin/bash
# Runs eval/run_countdown_espo_high_threshold_eval.sh on scicore: extends the ESPO countdown
# baseline fast_dllm sweep with thresholds 0.995/0.999/0.9995/0.9999 (canvases 128/256/512 = 12
# combos), pushed much closer to 1 than the existing 0.5-0.99 grid, to see whether accuracy keeps
# climbing toward the ESPO paper's ~80% Countdown number as decoding approaches fully sequential
# (see the eval script's own header for the full rationale).
#
# Writes into the SAME run directories as eval_countdown_espo_baseline_scicore.sbatch
# (espo_countdown_baseline{,_L256,_L512}), so no new notebook loader/plot code is needed --
# eval/espo_countdown_compare.ipynb already globs thr* under those directories.
#
# PRECONDITION: the merged ESPO base checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_countdown_llada.
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off (same pattern as the other ESPO countdown sweeps).
#SBATCH --job-name=eval_countdown_espo_high_threshold
#SBATCH --partition=a100
#SBATCH --time=23:00:00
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

bash run_countdown_espo_high_threshold_eval.sh "${GPU_LIST:-0,1}"
