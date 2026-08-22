#!/bin/bash
# Runs eval/run_livecodebench_sd_lengrade_target160_ckpt_L256train_eval.sh: LiveCodeBench pass@1
# fast_dllm threshold sweep (0.5-0.99) x checkpoints {2000,2500} x canvases {128,256,512} (42
# combos) for the length-graded code checkpoint at
# /scicore/home/rothvo/xu0005/dSDPO/checkpoints/sd_code_fastdllm_L256_lengrade_target160_19562328
# -- the only two checkpoints of this run still present on disk (500/1000/1500/3000/3500 have
# since been pruned by the training job's save_total_limit rotation; see the eval script's
# header). Already targeted for MBPP/HumanEval by
# eval_mbpp_sd_lengrade_target160_L256train_scicore.sbatch /
# eval_humaneval_sd_lengrade_target160_L256train_scicore.sbatch, now scored against
# LiveCodeBench as a third held-out benchmark (never trained on, same as MBPP/HumanEval).
#
# Idempotent: the script skips any thr dir that already has NUM_GPUS *_generations.json files, so
# if this hits the walltime before finishing all combos, just resubmit -- it picks up where it
# left off. NOTE: the LiveCodeBench subset grew from 150 to 516 problems (see "Expand LiveCodeBench
# cache" commit) after the 23h budget below was established for the naive-checkpoint LCB sweeps --
# each combo is more expensive now, so resubmission is more likely to be needed than it was for
# those earlier, smaller-dataset LCB jobs.
#SBATCH --job-name=eval_lcb_sd_lengrade_t160_L256train
#SBATCH --partition=a100
#SBATCH --exclude=sgc02,sgc01  # excluded across other eval jobs on these nodes after CUDA init
                         # failures (nvidia-smi showed both GPUs idle yet torch.Tensor.to() /
                         # torch.cuda.set_device() still failed with "device(s) busy or
                         # unavailable") -- see eval_mbpp_sd_lengrade_target160_L256train_scicore.sbatch
                         # for sgc02; sgc01 added 2026-08-22 after this same job hit the identical
                         # failure there twice in a row. Remove a node once confirmed fixed.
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

cd ~/dSDPO-lcb/eval

source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

ARTIFACT_DIR=/scicore/home/rothvo/xu0005/dSDPO
export HF_HOME="$ARTIFACT_DIR/hf_cache"
# NOTE: no HF_HUB_OFFLINE here, matching eval_mbpp_sd_lengrade_target160_L256train_scicore.sbatch
# -- the base MODEL (GSAI-ML/LLaDA-8B-Instruct) is already cached under this HF_HOME from prior
# evals on this account. LiveCodeBench itself needs no HF Hub access at eval time: its dataset is
# pre-fetched into the repo at dataset/livecodebench_release_v5_subset.jsonl (see
# eval/cache_livecodebench_subset.py's docstring -- scicore compute nodes have no internet
# access, hence the pre-fetch), so eval.py reads it from disk, not the Hub.

# tiktoken: parser_json.aggregate_results() (used in the summary step) needs the cl100k_base
# encoding, which requires internet on first download. Left unset here since it's worked without
# it for this same account's MBPP/HumanEval sweeps of this run (implying it's already cached
# under this account's default $HOME/.cache/tiktoken, shared with compute nodes) -- if the
# summary step fails with a tiktoken connection error, prime the cache from a login node first
# (`python3 -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"`) or uncomment and point
# this at a pre-populated directory:
# export TIKTOKEN_CACHE_DIR="$ARTIFACT_DIR/tiktoken_cache"

# faulthandler: cheap insurance against a repeat of the raw-SIGSEGV crash seen on the countdown
# eval sbatch (no Python traceback otherwise).
export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_livecodebench_sd_lengrade_target160_ckpt_L256train_eval.sh "${GPU_LIST:-0,1}"
