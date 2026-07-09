# Handoff — `fast-dllm-self-distill` branch

Self-distillation post-training of **LLaDA-8B-Instruct** to compress inference **NFE** (number of
forward passes / denoising steps) under the fast-dLLM confidence decoder, while preserving accuracy.
Datasets: **GSM8K** and **MATH-500**. Cluster: UvA IVI, partition `delta`, single node **ivi-cn033**
(8× RTX 6000 Ada 48 GB); each job uses **2 GPUs**.

Conda envs: **`d1`** for training + eval, **`rl-dllm`** for plotting.

---

## 1. Where the results live

The headline results are the **accuracy-vs-NFE Pareto** plots in **`eval/plots.ipynb`**.

The notebook is only a *renderer* — the data is under `eval/eval_results/`:
- **GSM8K**  → `eval/eval_results/fastdllm/<series>/thr<θ>/`
- **MATH-500** → `eval/eval_results/fastdllm_math/<series>/thr<θ>/`

Each `thr<θ>` dir holds `*_generations.json` files (one per rank). Accuracy is aggregated by
`eval/parse_and_get_acc.py`; **NFE = `metrics.mean_nfe`** inside each generations JSON (averaged over
ranks, weighted by `total_processed`). Series are named `sd<jobid>_ckpt<step>` (plus `baseline`,
`dparallel`).

Figures written to `eval/plots/`:
- `math500_acc_vs_nfe.{pdf,png}` — MATH-500 frontier, all models.
- `gsm8k_vs_math_acc_vs_nfe.{pdf,png}` — GSM8K vs MATH-500 side-by-side summary panel.

**Re-rendering the notebook** (no nbconvert/nbclient installed): run it through a kernel with
`/tmp/nb_exec.py` (executes every cell in order with cwd in `eval/`, embeds outputs, aborts the write
on any cell error) using the **`rl-dllm`** env. The notebook reads relative `eval_results/` paths, so
run it from `~/dSDPO/eval` (NOT a git worktree copy, which has no eval data).

---

## 2. How training jobs are submitted (speed distillation)

Every run is a **`.sbatch` + `.yaml` pair** in `diffu-grpo/slurm_scripts/`, submitted with `sbatch`:

```
sbatch diffu-grpo/slurm_scripts/<run>.sbatch
  → exports env: CONFIG, RUN_PREFIX, DATASET, NUM_ITER; then calls…
  → bash run_self_distill.sh                 # shared driver, identical for every run
  → accelerate launch --config_file accelerate_2gpu.yaml \
        self_distill_train.py --config $CONFIG \
        --dataset $DATASET --num_iterations $NUM_ITER --run_name $RUN_NAME ...   # 2 GPUs
  → SelfDistillTrainer   (diffu-grpo/self_distill_trainer.py)
```

- **`.yaml`** = all hyperparameters (`SelfDistillConfig` in `self_distill_train.py`):
  `max_completion_length`, `block_length`, `remasking: fast_dllm`, `sd_train_threshold`,
  `sd_divergence: jsd`, `sd_jsd_beta`, `sd_raw_rewards`, `num_iterations`, `sd_mc_samples`,
  `sd_teacher_reg`, etc.
- **`.sbatch`** = SLURM resources (`--gres=gpu:2`, `--partition=delta`, `--account=deltausers`) +
  the env exports + `bash run_self_distill.sh`. Artifacts go to `/nvmestore/mjazbec/dSDPO/`
  (`checkpoints/`, `wandb/`, `hf_cache/`).
- **`run_self_distill.sh`** is shared and unchanged per run — fully parameterized by env vars
  (`CONFIG`, `RUN_PREFIX`, `DATASET` default `gsm8k`, `NUM_ITER` default `4`, `LOGDIR`).

### ⚠️ Override gotcha (bit us twice)
`run_self_distill.sh` passes `--dataset $DATASET` and `--num_iterations $NUM_ITER` on the command
line, and **the command line OVERRIDES the yaml**. So a yaml's `dataset:` / `num_iterations:` are
**not authoritative** unless the sbatch also `export`s the matching value:
- MATH runs **must** `export DATASET=math` (else they train GSM8K despite `dataset: math`).
- On-policy runs **must** `export NUM_ITER=1` (else num_iterations=4 despite `num_iterations: 1`).

### Storage note
`/nvmestore` is **node-local to ivi-cn033** — invisible from the login node. To inspect checkpoints,
run a tiny `srun --nodelist=ivi-cn033 ... ls /nvmestore/...`. Checkpoints save every `save_steps`
(500) with `save_total_limit: 6`; the eval jobs snapshot the ones they need into
`/nvmestore/mjazbec/dSDPO/checkpoints_keep/sd<jobid>_ckpt<step>` first, so pruning can't delete a
checkpoint mid-eval.

### Runs behind the plotted series
| yaml/sbatch (`diffu-grpo/slurm_scripts/`) | job | dataset / len | plotted series |
|---|---|---|---|
| `self_distill_fastdllm_L128robust` | 186911 | GSM8K / L=128, robust reward | `sd186911_ckpt{1000,2000}` |
| `self_distill_fastdllm_L256` | 186720 | GSM8K / L=256 (rigidified — see §4) | `sd186720_ckpt{1000,2000}` |
| (185966, earlier branch) | 185966 | GSM8K / L=128 no-TR | `sd185966_ckpt2000` |
| (186544, earlier branch) | 186544 | GSM8K / L=128 strict reward | `sd186544_ckpt{1000,2000}` |
| `self_distill_fastdllm_L256_math` | 187566 | **MATH / L=256 (canvas-matched)** | `sd187566_ckpt{2000,3000}` |
| `self_distill_fastdllm_L128robust_onpolicy` | 188339 | GSM8K / L=128 on-policy control | **FAILED — see §5** |

---

## 3. How eval jobs are submitted

Evals are **separate** `.sbatch` files (in the top-level `slurm_scripts/`, some in `eval/`) that call
`eval/eval.py` via `torchrun --nproc_per_node 2`. Pattern (see `slurm_scripts/eval_math_sd187566.sbatch`
as the cleanest template):

```
torchrun --nproc_per_node 2 eval.py \
   --dataset {gsm8k|math} --gen_length 256 --block_length 32 \
   --remasking fast_dllm --threshold <θ> \
   --model_path GSAI-ML/LLaDA-8B-Instruct --checkpoint_path <keep_dir> \
   --output_dir eval_results/<subtree>/<series>/thr<θ>
```

- One job sweeps a **threshold grid** (θ ∈ {0.1 … 0.99}) for several checkpoints, sequentially, to
  stay ≤2 GPUs. The θ knob trades NFE for accuracy (higher θ = more forward passes = higher acc).
- **Idempotent**: each cell skips if `*_generations.json` already exists → safe to resubmit after a
  crash (a transient SIGSEGV during eval happened once; resubmit resumed cleanly).
- After a run, `parse_and_get_acc.aggregate_results(directory=...)` prints accuracy + effective tokens.
- Base model `GSAI-ML/LLaDA-8B-Instruct`; dParallel baseline `Zigeng/dParallel-LLaDA-8B-instruct`.

---

## 4. Key findings (one paragraph)

**L=256 on GSM8K regressed** (run 186720): self-distillation under a canvas *larger* than the natural
answer length collapses the effective-length variance (EOS-position rigidification — writes ~226
tokens for every problem regardless of difficulty), wasting NFE. Loss-masking fixes (`sd_exclude_eos`,
`sd_include_padding`, `sd_teacher_reg: trust-region`) all failed — it's fundamental to SD self-
sharpening under a loose canvas. **Fix = match the canvas to the task**: L=128 for GSM8K; L=256 only
for genuinely longer tasks. Confirmed by **187566 (L=256 MATH)**: length stayed adaptive (~250,
never pinned at the 256 cap) while **NFE compressed ~119 → ~46 (−61%)**. On MATH-500, its
`ckpt3000` is *more NFE-efficient* than `ckpt2000` — same ~32% accuracy ceiling at ~21% lower NFE —
and both hold the L=128 GSM8K-distilled frontier while dominating base and dParallel at cheap NFE.

---

## 5. Open items

- **On-policy control (188339) FAILED — unfinished experiment.** Goal: test whether `num_iterations=1`
  + `sd_mc_samples=4` (one on-policy update per generation, averaging 4 MC timestep draws) matches or
  beats 186911's off-policy data-reuse (`num_iterations=4`) on the GSM8K acc/NFE Pareto, at matched
  global_step ck1000/ck2000. The **`sd_mc_samples` knob is implemented and works** (in
  `self_distill_trainer.py::compute_loss`; default `1` = byte-identical to before). BUT `sd_mc_samples=4`
  holds K=4 SD-forward graphs → **OOM on 48 GB**. Attempted fix (enable `gradient_checkpointing`)
  **fails**: `ValueError: LLaDAModelLM does not support gradient checkpointing`. **To finish this run,
  reduce the K× memory another way** — e.g. `sd_mc_samples=2`, `per_device_train_batch_size=2`, or
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — then resubmit
  `self_distill_fastdllm_L128robust_onpolicy.{yaml,sbatch}` (remove the `gradient_checkpointing: true`
  line). It's a low-to-moderate-priority ablation (LR is tiny → small off-policy drift; no PPO-clip
  term so the reuse is an uncorrected small bias, not a broken regime).
- **Monitors**: `diffu-grpo/monitor_sd_<jobid>.py` are read-only log parsers (job state + reward /
  completion_length / NFE / collapse verdict). `monitor_sd_187566.py` (MATH keys) and
  `monitor_sd_188339.py` (GSM8K keys) are the current templates.

---

## 6. Repo map (quick)

```
diffu-grpo/
  run_self_distill.sh              # shared training driver (env-parameterized)
  accelerate_2gpu.yaml             # 2-GPU accelerate config
  self_distill_train.py            # entrypoint; SelfDistillConfig (all yaml fields live here)
  self_distill_trainer.py          # SelfDistillTrainer: generation w/ trajectory caching + SD loss
  data_utils.py                    # datasets (get_gsm8k_questions / get_math_questions = full Hendrycks MATH train)
  reward_func.py                   # correctness_reward_func{,_math}, format rewards
  slurm_scripts/self_distill_*.{yaml,sbatch}   # one pair per training run
  monitor_sd_<jobid>.py            # read-only health monitors
eval/
  eval.py                          # eval entrypoint (torchrun, fast_dllm decoder, NFE tracking)
  parse_and_get_acc.py             # accuracy aggregation
  plots.ipynb                      # THE results notebook
  eval_results/fastdllm{,_math}/   # raw eval outputs (data behind the plots)
  plots/                           # rendered figures
slurm_scripts/eval_*.sbatch        # eval jobs (call eval.py)
```
