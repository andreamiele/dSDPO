#!/bin/bash
# Code self-distill, L=256 canvas, fast_dllm remasking, ON-POLICY control: num_iterations=1 +
# sd_mc_samples=4 (fresh generation every step, no off-policy reuse; 4 MC t-draws/update instead
# of relying on num_iterations>1's reuse for per-trajectory t-coverage). No length grading, no
# other changes vs dsdpo_fast_sd_code_L256.sbatch (naive) -- isolates on-policy-vs-off-policy as
# the only variable. See the yaml (self_distill_fastdllm_L256_code_onpolicy.yaml) for the full
# motivation/writeup, including the num_train_epochs=4 step-budget-matching arithmetic.
#
# OOM: this exact combo (num_iterations=1 + sd_mc_samples=4) previously OOM'd on 48GB cards at
# the smaller L=128 canvas (HANDOFF.md §5, job 188339, unfinished/unresolved) --
# gradient_checkpointing is NOT available as a mitigation (LLaDAModelLM doesn't support it). It
# was then CONFIRMED to also OOM on an 80GB A100 at this L=256 config (torch.OutOfMemoryError
# during backward, ~78/79.25 GiB genuinely allocated -- a real capacity ceiling, not the
# fragmentation pattern PYTORCH_CUDA_ALLOC_CONF fixes). Rather than lower sd_mc_samples (which
# would weaken the on-policy ablation this config exists to run), moved to the h200 partition
# (141GB/GPU) instead -- sd_mc_samples stays at 4 in the yaml, unchanged science.
#SBATCH --job-name=sd_code_L256_onpolicy
#SBATCH --partition=h200
#SBATCH --time=4-00:00:00
#SBATCH --qos=h200-1week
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

# One of the HANDOFF-documented OOM fallbacks for sd_mc_samples=4's ~4x SD-forward activation
# memory (K forward graphs held until backward) -- set proactively, no downside if unneeded.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Silences the (harmless) "huggingface/tokenizers: ... forked, after parallelism has already
# been used" warning. reward_func.py's coding_reward_func forks a multiprocessing.Process per
# unit-test assertion per completion to sandbox-execute it -- present in every code-task run, but
# num_iterations=1 here means generation+reward-scoring (and therefore this fork burst) runs
# every optimizer step instead of every 4th, so it fires ~4x more often than the naive run and
# floods the log. Purely cosmetic: tokenizers is correctly disabling its own internal threading
# to stay fork-safe, not failing.
export TOKENIZERS_PARALLELISM=false

export DATASET=code
export CONFIG=slurm_scripts/self_distill_fastdllm_L256_code_onpolicy.yaml
export RUN_PREFIX=sd_code_fastdllm_L256_onpolicy

# REQUIRED, do not drop: run_self_distill.sh unconditionally passes `--num_iterations $NUM_ITER`
# on the accelerate launch command line, and that cmdline flag OVERRIDES the yaml's
# num_iterations: 1 (NUM_ITER defaults to 4 if unset). Without this export, the job silently
# trains OFF-policy (num_iterations=4) despite the yaml and job name saying otherwise --
# confirmed this exact bug in dsdpo_fast_sd_code_onpolicy_L256.sbatch (missing this export;
# its checkpoints turned out to have num_iterations=4, max_steps=18000 instead of the intended
# 4500, i.e. never actually ran on-policy). Do NOT copy that script's env-var block without
# also adding this line.
export NUM_ITER=1

bash run_self_distill.sh
