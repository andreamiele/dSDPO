#!/usr/bin/env python3
"""Materialize the compute-matched vanilla diffu-GRPO baseline draft (config + sbatch).

Run this when the SD-JSD training run (185251) finishes. It WRITES two draft files and
SUBMITS NOTHING. The baseline differs from the SD run ONLY in the loss (GRPO policy-gradient
advantage; no self-distillation, no trust-region teacher). Everything compute-relevant is
matched to self_distill_test.yaml:

  2 GPUs · num_generations=4 · per_device_train_batch_size=4 · gradient_accumulation_steps=4
  · num_iterations=4 · num_train_epochs=1 (=> same #optimizer steps over gsm8k)
  · same model (GSAI-ML/LLaDA-8B-Instruct, NOT the d1 SFT default) · lora_r=64 · load_in_4bit=false
  · max_completion_length=128 · block_length=32 · diffusion_steps=128 · lr=3e-6

NOTE on "compute-matched": this matches STEPS / DATA / UPDATES. The SD run's trust-region
teacher adds ~1 extra forward per diffusion step during generation (~2x gen FLOPs), so on a
pure wall-clock/FLOP basis the SD run spent more per step. Decide which fairness you want.
Method differences kept as GRPO defaults: sync_ref_model=true/every-64 (SD had it off).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SLURM = os.path.join(HERE, "slurm_scripts")

CONFIG = """\
#----------------------------------------------------------------------------------------------------
# Vanilla diffu-GRPO baseline, COMPUTE-MATCHED to SD-JSD run 185251 (self_distill_test.yaml).
# Differs ONLY in the loss: GRPO policy-gradient advantage (no self-distillation / trust-region teacher).
# ModelConfig
use_peft: true
torch_dtype: bfloat16
load_in_4bit: false                      # match SD (full bf16, not 4bit; d1 default is 4bit)
model_path: GSAI-ML/LLaDA-8B-Instruct    # match SD start model (NOT the d1 SFT'd default)

attn_implementation: flash_attention_2

lora_r: 64                               # match SD (d1 default is 128)
lora_alpha: 32
lora_dropout: 0.05
peft_task_type: CAUSAL_LM

# GRPOConfig
dataset: gsm8k
seed: 42
bf16: true

# d1/GRPO reference-model syncing kept (part of the GRPO method); NOTE the SD run had this OFF.
sync_ref_model: true
ref_model_sync_steps: 64

adam_beta1: 0.9
adam_beta2: 0.99
weight_decay: 0.1
max_grad_norm: 0.2

use_vllm: false

warmup_ratio: 0.0001
logging_steps: 1
learning_rate: 3e-6
lr_scheduler_type: constant_with_warmup

# --- compute-match knobs (identical to the SD run) ---
num_generations: 4
num_train_epochs: 1                      # 1 epoch over gsm8k => same #steps as SD (same batch/gen config)
per_device_eval_batch_size: 1
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
num_iterations: 4                        # GRPO inner PG updates per rollout (SD used 4; d1 default 12)

gradient_checkpointing: false
gradient_checkpointing_kwargs:
  use_reentrant: false

resume_from_checkpoint: false

run_name: grpo_baseline_gsm8k_2gpu
output_dir: checkpoints/grpo_baseline_gsm8k_2gpu

save_steps: 500
save_strategy: steps
save_total_limit: 2

# Diffusion-specific (match SD)
max_completion_length: 128
max_prompt_length: 200
block_length: 32
diffusion_steps: 128
generation_batch_size: 8
remasking: low_confidence
random_masking: true
p_mask_prompt: 0.15
beta: 0.04
epsilon: 0.5
num_iterations: 4
"""

SBATCH = """\
#!/bin/bash
#SBATCH --job-name=grpo_baseline
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Compute-matched vanilla diffu-GRPO baseline for the SD-JSD run. Mirrors self_distill.sbatch
# but launches diffu_grpo_train.py (GRPO loss) instead of self_distill_train.py.

cd ~/dSDPO/diffu-grpo

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

# Route large artifacts to the node-local NVMe store on ivi-cn033 (same as the SD run)
ARTIFACT_DIR=/nvmestore/mjazbec/dSDPO
mkdir -p "$ARTIFACT_DIR"/hf_cache "$ARTIFACT_DIR"/checkpoints "$ARTIFACT_DIR"/wandb
export HF_HOME="$ARTIFACT_DIR/hf_cache"
export LOGDIR="$ARTIFACT_DIR/checkpoints"
export WANDB_DIR="$ARTIFACT_DIR/wandb"
export WANDB_PROJECT=dSDPO-self-distill   # same project so the baseline curve overlays the SD curve

DATASET="gsm8k"
RUN_NAME=grpo_baseline_gsm8k_2gpu_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=GSAI-ML/LLaDA-8B-Instruct
NUM_ITER=4   # match SD (compute-match knob)
MASTER_PORT=$(( 10000 + (${SLURM_JOB_ID:-0} % 20000) ))

accelerate launch \\
    --config_file accelerate_2gpu.yaml \\
    --main_process_port ${MASTER_PORT} diffu_grpo_train.py \\
    --config slurm_scripts/grpo_baseline_gsm8k.yaml \\
    --model_path $MODEL_PATH \\
    --dataset $DATASET \\
    --run_name $RUN_NAME \\
    --num_iterations $NUM_ITER \\
    --output_dir $LOGDIR/$RUN_NAME
"""


def main():
    cfg = os.path.join(SLURM, "grpo_baseline_gsm8k.yaml")
    sb = os.path.join(SLURM, "grpo_baseline.sbatch")
    with open(cfg, "w") as f:
        f.write(CONFIG)
    with open(sb, "w") as f:
        f.write(SBATCH)
    print("Drafted compute-matched diffu-GRPO baseline (NOT submitted):")
    print(f"  config: {cfg}")
    print(f"  sbatch: {sb}")
    print("Launch with:  sbatch slurm_scripts/grpo_baseline.sbatch   (from ~/dSDPO/diffu-grpo)")


if __name__ == "__main__":
    main()
