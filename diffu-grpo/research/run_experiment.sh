#!/bin/bash
# Fixed-budget experiment launcher for the LOO-training autoresearch loop (see research_loo.md).
# Always pins to GPUs 4,5 and always runs for a bounded number of optimizer steps so
# experiments are cheap and comparable regardless of what diffu_sdpo_trainer.py changes.
#
# Usage:
#   cd diffu-grpo/research
#   bash run_experiment.sh > run.log 2>&1
#
# Env overrides:
#   MAX_STEPS   (default 25)   -- optimizer steps per experiment
#   CONFIG      (default slurm_scripts/diffu_sdpo_gsm8k_fastdllm_L256.yaml, resolved from diffu-grpo/)
#   RUN_TAG     (default a timestamp) -- used in run_name / output_dir so runs don't collide
set -e

cd "$(dirname "$0")/.."   # -> diffu-grpo/

MAX_STEPS=${MAX_STEPS:-25}
CONFIG=${CONFIG:-slurm_scripts/diffu_sdpo_gsm8k_fastdllm_L256.yaml}
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
RUN_NAME=research_loo_${RUN_TAG}
MASTER_PORT=$(( 20000 + (RANDOM % 20000) ))

source ../.venv/bin/activate

CUDA_VISIBLE_DEVICES=4,5 accelerate launch \
    --config_file accelerate_2gpu.yaml \
    --main_process_port ${MASTER_PORT} diffu_sdpo_train.py \
    --config ${CONFIG} \
    --model_path GSAI-ML/LLaDA-8B-Instruct \
    --dataset gsm8k \
    --run_name ${RUN_NAME} \
    --num_iterations 4 \
    --max_steps ${MAX_STEPS} \
    --save_strategy no \
    --report_to none \
    --output_dir research/scratch_checkpoints/${RUN_NAME}
