#!/bin/bash
# MATH self-distill, L=512 canvas, length-graded SD weight, sd_length_target=450 (loose bracket
# end of the 300/450 sweep around the target=400 run -- currently the recommended direction, see
# discussion in-repo). See the yaml (self_distill_fastdllm_L512_math_lengrade_target450.yaml) for
# the full writeup.
#SBATCH --job-name=sd_math_L512_lengrade_t450
#SBATCH --partition=a100-80g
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

cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb

export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=huggingface   # same wandb project as the other (local) runs, so they group together

export DATASET=math
export CONFIG=slurm_scripts/self_distill_fastdllm_L512_math_lengrade_target450.yaml
export RUN_PREFIX=sd_math_fastdllm_L512_lengrade_target450   # -> wandb run name sd_math_fastdllm_L512_lengrade_target450_<slurm_job_id>, matching the sd_math_fastdllm_L512_lengrade_<timestamp> naming of the local runs

bash run_self_distill.sh
