#!/bin/bash
# Runs eval/run_math_baseline_eval.sh on scicore: MATH-500 accuracy fast_dllm threshold sweep
# (canvases 128/256/512 x thresholds 0.6-0.99 = 18 combos) for the raw GSAI-ML/LLaDA-8B-Instruct
# model, no self-distill adapter -- the baseline companion to eval_math_onpolicy_L256train_scicore.sbatch
# and every other MATH-500 SD checkpoint eval in this repo.
#
# L=512 reuses the existing base_L512_probe run (already has a full 6-threshold grid from
# run_math_L512_probe.sh) -- the underlying script's idempotency check finds it already done and
# skips straight to the new L=128/L=256 sweeps, so this job does NOT re-spend GPU time on L=512.
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off (same pattern as the code/mbpp baseline evals).
#SBATCH --job-name=eval_math_baseline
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
# NOTE: no HF_HUB_OFFLINE here. GSAI-ML/LLaDA-8B-Instruct is very likely already cached, but
# eval.py also has to load the HuggingFaceH4/MATH-500 DATASET from the Hub -- per the same note
# in eval_humaneval_baseline_scicore.sbatch / eval_mbpp_baseline_scicore.sbatch, HF_HUB_OFFLINE=1
# previously failed with "ConnectionError: ... OfflineModeIsEnabled" on a not-yet-cached dataset.
# Let this job fetch it once; it'll be cached under $HF_HOME after.

# faulthandler: a raw SIGSEGV crashed the countdown eval sbatch once with no Python traceback
# (see eval_countdown_gdsd_sd_L128train_scicore.sbatch); cheap to enable here too so a repeat
# prints the C-level stack instead of silently dying.
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_math_baseline_eval.sh "${GPU_LIST:-0,1}"
