#!/bin/bash
# Runs eval/run_sudoku_wd1_baseline_eval.sh on scicore: fast_dllm threshold sweep
# (canvases 128/256/512 x thresholds 0.5-0.95 = 18 combos) for the merged WD1 Sudoku checkpoint
# (diffusion-reasoning/sudoku-wll-neg-pos-2500), no self-distill adapter -- the fast_dllm
# operating-point frontier for this checkpoint, to compare against its own paper protocol (fixed
# low_confidence, diffusion_steps=gen_length//2 -- see
# eval/run_sudoku_wd1_paper_match_local_test.sh) the same way it was done for ESPO Countdown.
#
# PRECONDITION: the merged WD1 checkpoint must already exist at
# /scicore/home/rothvo/xu0005/dSDPO/merged_checkpoints/wd1_sudoku_2500_llada -- a single-stage
# merge of diffusion-reasoning/sudoku-wll-neg-pos-2500 onto raw GSAI-ML/LLaDA-8B-Instruct (no SFT
# chain -- see eval/run_sudoku_wd1_paper_match_local_test.sh's header for why, and for the caveat
# that this checkpoint's real ceiling is ~25%/23% @256/512, not the paper's 76%/63% headline,
# which comes from a more-trained checkpoint that isn't publicly released). Merge locally via
# diffu-grpo/merge_lora_checkpoint.py and transfer the resulting directory to this path on scicore.
#
# Idempotent: the underlying script skips any thr dir that already has NUM_GPUS
# *_generations.json files, so if this hits the walltime before finishing all combos, just
# resubmit -- it picks up where it left off (same pattern as the ESPO countdown baseline sweep).
#SBATCH --job-name=eval_sudoku_wd1_baseline
#SBATCH --partition=a100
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
# NOTE: no HF_HUB_OFFLINE here -- the merged WD1 checkpoint is a local path, not a HF repo, so
# nothing needs fetching for --model_path itself (same note as the ESPO checkpoint sweeps).

export PYTHONFAULTHANDLER=1

echo "==== GPU diagnostic ===="
echo "SLURM_JOB_ID=$SLURM_JOB_ID  SLURM_JOB_NODELIST=$SLURM_JOB_NODELIST  SLURM_GPUS_ON_NODE=${SLURM_GPUS_ON_NODE:-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,compute_mode,utilization.gpu --format=csv
echo "========================"

bash run_sudoku_wd1_baseline_eval.sh "${GPU_LIST:-0,1}"
