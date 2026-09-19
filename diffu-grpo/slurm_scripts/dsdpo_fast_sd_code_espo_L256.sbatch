#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking: runs
# self_distill_fastdllm_code_espo_L256.yaml, continuing from GSAI-ML/ESPO-Code (the ESPO paper's
# own RL-trained code checkpoint) rather than raw GSAI-ML/LLaDA-8B-Instruct. Mirrors
# dsdpo_fast_sd_code_L256.sbatch's structure (pure naive SD: beta=0.0, sd_teacher_reg=none) but is
# the ESPO counterpart, same relationship dsdpo_fast_sd_countdown_espo_L256.sbatch has to
# dsdpo_fast_sd_countdown_gdsd_L256.sbatch.
#
# IMPORTANT: like the countdown_espo/countdown_gdsd sbatch scripts, this calls accelerate launch
# directly instead of chaining through run_self_distill.sh, since that script hardcodes
# MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct rather than the prepared ESPO-Code checkpoint.
#SBATCH --job-name=sd_code_espo_L256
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
export WANDB_PROJECT=huggingface   # same wandb project as the other runs, so they group together

DATASET=code
CONFIG=slurm_scripts/self_distill_fastdllm_code_espo_L256.yaml
RUN_PREFIX=sd_code_espo_fastdllm_L256
RUN_NAME=${RUN_PREFIX}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH="$ARTIFACT_DIR/merged_checkpoints/espo_code_llada"   # prepared locally via
                                                                 # diffu-grpo/prepare_full_checkpoint.py
                                                                 # and copied here -- see that script
NUM_ITER=4

# Unique master port per SLURM job (matches run_self_distill.sh's scheme).
MASTER_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))

accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port ${MASTER_PORT} self_distill_train.py \
    --config $CONFIG \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir $LOGDIR/$RUN_NAME
