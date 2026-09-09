#!/bin/bash
# Countdown ESPO self-distill, L=128 canvas, fast_dllm remasking: runs
# self_distill_fastdllm_countdown_espo_L128.yaml, continuing from GSAI-ML/ESPO-Countdown (the
# ESPO paper's own RL-trained Countdown LoRA, merged into GSAI-ML/LLaDA-8B-Instruct) rather than
# diffusion-reasoning/gdsd_countdown_llada. Mirrors dsdpo_fast_sd_countdown_gdsd_noreward_L128.sbatch's
# structure but is the reward-weighted run (no sd_reward_weighting ablation), i.e. the ESPO
# counterpart of self_distill_fastdllm_countdown_gdsd.yaml at the same L=128 canvas.
#
# PREREQUISITE: submit merge_espo_countdown.sbatch once first -- it produces the merged checkpoint
# at $ARTIFACT_DIR/merged_checkpoints/espo_countdown_llada that model_path below points to.
#
# IMPORTANT: like the countdown_gdsd sbatch scripts, this calls accelerate launch directly instead
# of chaining through run_self_distill.sh, since that script hardcodes
# MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct rather than the merged ESPO checkpoint.
#SBATCH --job-name=sd_countdown_espo_L128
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

DATASET=countdown
CONFIG=slurm_scripts/self_distill_fastdllm_countdown_espo_L128.yaml
RUN_PREFIX=sd_countdown_espo_fastdllm_L128
RUN_NAME=${RUN_PREFIX}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH="$ARTIFACT_DIR/merged_checkpoints/espo_countdown_llada"   # see merge_espo_countdown.sbatch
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
