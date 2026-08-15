#!/bin/bash
# Countdown GDSD self-distill, L=128 canvas, fast_dllm remasking, NO-REWARD ABLATION: runs
# self_distill_fastdllm_countdown_gdsd_L128_noreward.yaml, which sets sd_reward_weighting: false
# so the SD loss drops the reward-weighted multiplication entirely -- every valid position of every
# rollout is weighted 1.0 (pure trajectory-internal divergence, no reward signal). Single-variable
# A/B against the reward-weighted L=128 GDSD countdown run (same continued-from checkpoint, same
# canvas, same num_iterations=4) -- mirrors dsdpo_fast_sd_countdown_gdsd_noreward_L256.sbatch's
# ablation at L=128 instead of L=256.
#
# IMPORTANT: this continues training from diffusion-reasoning/gdsd_countdown_llada (the GDSD
# paper's own RL-trained Countdown checkpoint), NOT the raw LLaDA-8B-Instruct that
# run_self_distill.sh hardcodes (MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct) -- so, like the other
# countdown_gdsd sbatch scripts, this script calls accelerate launch directly instead of chaining
# through run_self_distill.sh.
#SBATCH --job-name=sd_countdown_L128_noreward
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
CONFIG=slurm_scripts/self_distill_fastdllm_countdown_gdsd_L128_noreward.yaml
RUN_PREFIX=sd_countdown_gdsd_fastdllm_L128_noreward
RUN_NAME=${RUN_PREFIX}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=diffusion-reasoning/gdsd_countdown_llada   # NOT GSAI-ML/LLaDA-8B-Instruct -- see note above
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
