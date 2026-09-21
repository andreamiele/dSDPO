#!/bin/bash
# Runs eval/run_gsm8k_baseline_eval.sh on scicore: GSM8K accuracy fast_dllm threshold sweep
# (canvases 128/512 x thresholds 0.5-0.99 = 14 combos) for the raw GSAI-ML/LLaDA-8B-Instruct
# model, no self-distill adapter -- fills the missing L=128/L=512 baseline gap flagged from
# eval/cross_task_ckpt_compare.ipynb (GSM8K's baseline was previously L=256-only).
#
# L=256 is deliberately NOT included: it already has a full 9-threshold "baseline" run, but that
# data isn't necessarily present under eval_results/ on whatever machine/scicore account runs
# this job (eval_results/ is gitignored, so it doesn't travel with the repo) -- rather than rely
# on an idempotency check that might not find it and silently re-run it, L=256 is left out of
# the sweep entirely. See the eval script's header for the same note.
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off (same pattern as the math/code baseline evals).
#SBATCH --job-name=eval_gsm8k_baseline
#SBATCH --partition=a100
#SBATCH --exclude=sgc02  # excluded across other eval jobs on this node after CUDA init failures
                         # (nvidia-smi showed both GPUs idle yet torch.Tensor.to() still failed
                         # with "device(s) busy or unavailable") -- see
                         # eval_humaneval_sd_L256train_scicore.sbatch. Remove once the node is
                         # confirmed fixed.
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
# NOTE: no HF_HUB_OFFLINE here, matching eval_math_baseline_scicore.sbatch / eval_mbpp_baseline_
# scicore.sbatch -- GSAI-ML/LLaDA-8B-Instruct and the GSM8K dataset are both very likely already
# cached under this HF_HOME from the existing L=256 baseline and dparallel_L128/256/512 runs, but
# HF_HUB_OFFLINE=1 has previously failed with a ConnectionError on a not-yet-cached asset in
# those same scripts' history. Let this job fetch anything missing once; it'll be cached after.

# faulthandler: a raw SIGSEGV crashed the countdown eval sbatch once with no Python traceback
# (see eval_countdown_gdsd_sd_L128train_scicore.sbatch); cheap to enable here too so a repeat
# prints the C-level stack instead of silently dying.
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_gsm8k_baseline_eval.sh "${GPU_LIST:-0,1}"
