#!/bin/bash
#SBATCH --job-name=fastdllm_smoke
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# Smoke test: validate fast_dllm (confidence-threshold) decoding + NFE tracking
# on a tiny subset (16 examples), baseline AND ckpt-2000, before the full sweep.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache

CKPT=/nvmestore/mjazbec/dSDPO/checkpoints/sd_gsm8k_test_2gpu_185251/checkpoint-3736
MODEL=GSAI-ML/LLaDA-8B-Instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

echo "############ SMOKE: baseline, fast_dllm thr=0.9, limit=16 ############"
torchrun --nproc_per_node 1 --master_port $PORT eval.py \
  --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
  --remasking fast_dllm --threshold 0.9 --limit 16 \
  --model_path "$MODEL" --output_dir eval_results/_smoke/baseline

echo "############ SMOKE: ckpt-2000, fast_dllm thr=0.9, limit=16 ############"
torchrun --nproc_per_node 1 --master_port $PORT eval.py \
  --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
  --remasking fast_dllm --threshold 0.9 --limit 16 \
  --checkpoint_path "$CKPT" --model_path "$MODEL" --output_dir eval_results/_smoke/ckpt2000

echo "############ SMOKE NFE/accuracy readout ############"
python - <<'PY'
import glob, json
for d in ["eval_results/_smoke/baseline", "eval_results/_smoke/ckpt2000"]:
    fs = glob.glob(f"{d}/*_generations.json")
    if not fs:
        print(f"{d}: NO OUTPUT"); continue
    j = json.load(open(fs[0]))
    nfes = [g["nfe"] for g in j["generations"]]
    print(f"{d}: n={len(nfes)} mean_nfe={sum(nfes)/len(nfes):.1f} "
          f"min={min(nfes)} max={max(nfes)} (vs fixed T=256) | metrics.mean_nfe={j['metrics'].get('mean_nfe')}")
PY
echo "SMOKE DONE"
