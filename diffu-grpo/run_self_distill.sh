#!/bin/bash
export LOGDIR=${LOGDIR:-checkpoints}
mkdir -p $LOGDIR

DATASET=${DATASET:-gsm8k}   # overridable via env (e.g. the MATH sbatch exports DATASET=math);
                            # the cmdline --dataset below overrides the yaml's `dataset:` field.
# Config + run-name prefix are overridable via env (defaults reproduce prior behaviour).
CONFIG=${CONFIG:-slurm_scripts/self_distill_test.yaml}
RUN_PREFIX=${RUN_PREFIX:-sd_${DATASET}_test_2gpu}
# Unique per SLURM job (falls back to a timestamp when run outside SLURM)
RUN_NAME=${RUN_PREFIX}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=${NUM_ITER:-4} # inner updates per generation; env-overridable (cmdline --num_iterations
                        # below overrides the yaml's num_iterations -- set NUM_ITER=1 for on-policy)

# Unique master port per SLURM job so concurrent jobs on the same node
# (delta = single node ivi-cn033) don't collide on the distributed comm port.
MASTER_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))

# Accelerate config is env-overridable (default = 2-GPU). Set ACCEL_CONFIG=accelerate_1gpu.yaml
# for single-GPU runs (e.g. CUDA_VISIBLE_DEVICES=6).
ACCEL_CONFIG=${ACCEL_CONFIG:-accelerate_2gpu.yaml}

accelerate launch \
    --config_file ${ACCEL_CONFIG} \
    --main_process_port ${MASTER_PORT} self_distill_train.py \
    --config $CONFIG \
    --model_path $MODEL_PATH \
    --dataset $DATASET \
    --run_name $RUN_NAME \
    --num_iterations $NUM_ITER \
    --output_dir $LOGDIR/$RUN_NAME
