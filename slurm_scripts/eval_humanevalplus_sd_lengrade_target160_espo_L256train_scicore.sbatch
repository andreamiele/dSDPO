#!/bin/bash
# Runs eval/run_humanevalplus_sd_lengrade_target160_ckpt_espo_L256train_eval.sh on scicore: HumanEval+ pass@1 fast_dllm threshold
# sweep (checkpoints 500..3000 x canvases 128/256/512 x thresholds 0.5-0.99 = up to 126 combos --
# checkpoints 3500-5000 also exist on disk but aren't swept here yet)
# for the ESPO-Code, L=256-trained checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_espo_fastdllm_L256_lengrade_target160_22854403
# (length-graded SD weight: sd_length_penalty=1.0, sd_length_target=160 -- the ONLY change vs the naive ESPO-Code run).
#
# PRECONDITION: the merged ESPO-Code checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/espo_code_llada (prepared locally via
# diffu-grpo/prepare_full_checkpoint.py and copied to this path on scicore).
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off (same pattern as the other code/countdown eval sbatch scripts).
#SBATCH --job-name=eval_humanevalplus_sd_lengrade_target160_espo_L256train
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
# NOTE: no HF_HUB_OFFLINE here -- the merged ESPO-Code checkpoint is a local path, not a HF repo,
# so nothing needs fetching for --model_path itself, but eval.py may still need to fetch the
# HumanEval+ dataset from the Hub the first time (same note as eval_code_sd_L256train_scicore.sbatch).

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_humanevalplus_sd_lengrade_target160_ckpt_espo_L256train_eval.sh "${GPU_LIST:-0,1}"
