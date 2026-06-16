#!/bin/bash
#SBATCH --job-name=eval_dparallel_smoke
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --mem=120G
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

# SMOKE: verify the dParallel checkpoint (Zigeng/dParallel-LLaDA-8B-instruct) loads and
# produces parseable answers under OUR harness + confidence-threshold (fast_dllm) decoder,
# before committing to the full threshold sweep. thr=0.5 (dParallel's recommended), limit=100.
# The ~16GB full model downloads to node-local NVMe (HF_HOME below), never the login/home dir.

cd ~/dSDPO/eval
source $(conda info --base)/etc/profile.d/conda.sh
conda activate d1

# Route the HF download to node-local NVMe on ivi-cn033 (login/home dir has no space).
export HF_HOME=/nvmestore/mjazbec/dSDPO/hf_cache
export HF_HUB_CACHE=/nvmestore/mjazbec/dSDPO/hf_cache/hub
mkdir -p "$HF_HUB_CACHE"

MODEL=Zigeng/dParallel-LLaDA-8B-instruct
PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))
OUT="eval_results/fastdllm/dparallel_smoke/thr0.5"
mkdir -p "$OUT"

echo "================ dParallel SMOKE | fast_dllm thr=0.5 | L=256 | limit=100 ================"
torchrun --nproc_per_node 2 --master_port $PORT eval.py \
  --dataset gsm8k --batch_size 8 --gen_length 256 --block_length 32 \
  --remasking fast_dllm --threshold 0.5 --limit 100 \
  --model_path "$MODEL" --output_dir "$OUT"

echo "---- accuracy (smoke) ----"
python -c "from parse_and_get_acc import aggregate_results; aggregate_results(directory='$OUT')"

echo "---- sample completions (eyeball format/extraction) ----"
python - <<'PY'
import glob, json
fp = sorted(glob.glob('eval_results/fastdllm/dparallel_smoke/thr0.5/*_generations.json'))[0]
gens = json.load(open(fp))['generations']
nfes = [g['nfe'] for g in gens if g.get('nfe') is not None]
print(f"mean NFE = {sum(nfes)/len(nfes):.1f}  (n={len(gens)})")
for ex in gens[:3]:
    gen = ex['generations']
    gen = gen[0] if isinstance(gen, list) else gen
    print("=" * 70)
    print("GROUND TRUTH:", ex.get('ground_truth'))
    print("GENERATION  :", str(gen)[:500])
PY
echo "dParallel smoke complete."
