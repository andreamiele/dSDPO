# research_loo: autonomous research loop for the LOO-final SDPO teacher

Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch): give an agent
a small, real training setup and let it experiment autonomously, hill-climbing on a fixed
metric with a fixed time/step budget, logging every attempt, keeping what works and discarding
what doesn't. This file is the "program.md" for that loop, adapted to `dSDPO`'s
`DiffusionSDPOTrainer` (donor-distillation SDPO for masked diffusion LMs, LOO-final teacher).

**Run this in a dedicated `tmux` session** (or equivalent) so it survives your terminal/SSH
disconnecting — the loop is meant to run for hours unattended:

```bash
tmux new -s research_loo
cd ~/dSDPO/diffu-grpo/research
# then launch your agent (claude, codex, etc.) inside this tmux pane and paste the kickoff
# prompt from the "Kickoff" section at the bottom of this file.
```

## Hardware constraint — READ FIRST

**Only ever use GPUs 4 and 5** (`CUDA_VISIBLE_DEVICES=4,5`). GPUs 0-3 may be idle or used by
others; GPUs 6-7 are routinely used by labmates (e.g. `xu0005`) for real training runs — check
`nvidia-smi` before every experiment and NEVER touch a GPU with an existing process you did not
start. If GPUs 4-5 are occupied by a real (non-research-loop) training run when you start, STOP
and ask the human before killing anything — do not assume a running job is disposable.

`research/run_experiment.sh` already hardcodes `CUDA_VISIBLE_DEVICES=4,5`. Do not change this.

## Background: what SDPO / the LOO-final teacher is

Read `diffu_sdpo_trainer.py`'s module docstring (top of file) and the `_sdpo_loss` docstring in
full before touching anything — they explain the actual objective this loop is trying to
improve. Short version:

- For each GRPO group with at least one correct ("donor") rollout on GSM8K:
  - **Student**: `model([prompt | donor_y0 with a random mask M])` — WITH gradient.
  - **Teacher**: for each masked position `i`, `model([prompt | remask_i(donor_y0)])` — remask
    ONLY position `i` (all other positions, including the rest of `M`, stay at their true clean
    token) — NO gradient. This is the paper's **leave-one-out-final teacher**:
    `p_i^loo = pi_theta(. | x, remask_i(y0))_i`.
  - Under `remasking: fast_dllm` (block decoding), `remask_i` ALSO remasks every position in
    blocks strictly after `i`'s own block, so the teacher never sees future-block content the
    real block-decoding rollout didn't have access to when it committed to `i`. This is the
    "block-diffusion causality fix" — see the comments around `block_length` in `_sdpo_loss`.
  - Loss = `V(y0)`-weighted mean KL/JSD(student `||` sg[teacher]) over masked positions and
    donors, averaged across groups.
- `_divergence()` supports `sd_divergence='kl'` (reverse-KL) or `'jsd'` (bounded, symmetric).
- This trains the model to make its *early, noisy* predictions already agree with what it would
  predict *later*, with more context, along its own successful decoding trajectories — turning
  a single sparse end-of-sequence correctness reward into dense, per-position supervision.

**The full theoretical framing** (success-conditioned posterior matching, why LOO-final is a
principled approximation, how it relates to commitment teachers / feedback-conditioned teachers)
is in `SDPO_formulations.pdf` at the repo root. Skim it if you want to justify a more ambitious
change (e.g. a different teacher construction) instead of just tuning existing knobs.

## Setup

1. **Agree on a run tag** with whoever is present (or just use a UTC timestamp, e.g. `jul03`).
   Branch name: `research-loo/<tag>`.
2. `cd ~/dSDPO && git status` — confirm you're starting from a clean `sdpo-trajectory` (or
   whatever the current base branch is), fetch + fast-forward first if behind.
3. `git checkout -b research-loo/<tag>`
4. Read the in-scope files in full (see "Editable scope" below).
5. Confirm the venv works: `source ../.venv/bin/activate && python -c "import torch, trl, transformers, deepspeed; print('ok')"`
   from `diffu-grpo/`. If this venv doesn't exist, tell the human — do not try to `pip install`
   a whole new environment yourself without asking (deepspeed/flash-attn builds are slow and
   version-sensitive; see the venv's construction notes if you need to rebuild it).
6. Initialize `research/results.tsv` with just the header row (see format below).
7. Run ONE experiment as-is (no code changes) to establish the baseline — see "The experiment
   loop" below for exact commands. Confirm it runs to completion without crashing before doing
   anything else.

## Editable scope

**What you CAN do:**
- Modify `diffu-grpo/diffu_sdpo_trainer.py` — the `DiffusionSDPOTrainer` class. This is where
  `_sdpo_loss`, `_divergence`, the LOO teacher construction, chunking (`sd_teacher_chunk_size`),
  and the block-causality masking all live. Everything here is fair game: alternative teacher
  constructions, alternative divergences, different masking strategies, different weighting
  schemes, chunking/batching strategy, etc.
- Modify `diffu-grpo/slurm_scripts/diffu_sdpo_gsm8k_fastdllm_L256.yaml` — hyperparameters:
  `sd_divergence`, `sd_jsd_beta`, `sdpo_lambda`, `sd_train_threshold`, `sd_teacher_chunk_size`,
  `learning_rate`, `lora_r`/`lora_alpha`/`lora_dropout`, `block_length`, `p_mask_prompt`, donor
  eligibility knobs (`sdpo_donor_min_correctness*`), etc. Do NOT change `dataset`, `model_path`,
  `max_completion_length`/`max_prompt_length` (changes the task/comparability), or anything
  related to `save_steps`/`output_dir` (the harness controls those via CLI overrides).

**What you CANNOT do:**
- Modify `diffu_sdpo_train.py`, `reward_func.py`, `data_utils.py`, or any other trainer
  (`diffu_grpo_trainer.py`, `self_distill_trainer.py`, `sdpo_traj_trainer.py`, etc.) — those are
  shared infrastructure and out of scope for this loop.
- Modify `research/run_experiment.sh` or `research/parse_metrics.py` — the fixed harness. If you
  think the harness itself is flawed (e.g. the metric is wrong, the budget is too short to see
  anything), STOP and ask the human rather than silently changing the measurement tool.
- Install new packages. Only what's already in the venv.
- Touch GPUs other than 4,5, or another process's checkpoints/logs.

**Simplicity criterion** (same as upstream autoresearch): all else equal, simpler is better. A
tiny metric improvement that adds a pile of special-casing is probably not worth it. Deleting
code (e.g. simplifying the LOO teacher construction) while holding the metric roughly constant
is a good outcome, not a null one.

## Running an experiment

```bash
cd diffu-grpo/research
MAX_STEPS=25 bash run_experiment.sh > run.log 2>&1
```

This is a fixed-budget experiment: **25 optimizer steps** (~7-10 minutes wall clock on 2x H200
at the time this was written — recalibrate if your hardware differs, but keep it fixed across
experiments so they stay comparable). It:
- Pins to GPUs 4,5.
- Uses `slurm_scripts/diffu_sdpo_gsm8k_fastdllm_L256.yaml` as the base config (whatever you've
  edited it to).
- Disables checkpointing (`--save_strategy no`) and wandb (`--report_to none`) — this loop reads
  local logs only, it does not pollute the real `andrea-miele/sdpo` wandb project.
- Writes scratch outputs under `research/scratch_checkpoints/<run_name>/` — feel free to `rm -rf`
  this directory between experiments, nothing there is meant to be kept.

Override `MAX_STEPS`, `CONFIG`, or `RUN_TAG` via env vars if genuinely needed (e.g. a much
larger `MAX_STEPS` for a final confirmation run of your best finding) — but keep the *default*
loop iterations at a fixed, cheap budget.

## Reading results

```bash
python parse_metrics.py run.log
```

Prints a summary and a `SUMMARY_LINE` you can log to the TSV. The key fields:

- **`sdpo_loss_last5_mean`** — mean SDPO loss over the last 5 logged optimizer steps. This is
  your primary optimization target: **lower is better**, but see the caveat below.
- **`correctness_reward_mean`** — mean GSM8K correctness reward across the whole run (not just
  the tail). A secondary signal: if a change tanks this while "improving" `sdpo_loss`, that's
  a red flag, not a win (e.g. the student could be trivially matching a degenerate teacher).
- **`donor_frac_mean`** — mean fraction of GRPO groups with an eligible donor. If this collapses
  toward 0 across an experiment, the SDPO loss has no real signal for most of the run regardless
  of what `sdpo_loss` says — treat such a run as inconclusive, not as a genuine improvement.
- **`grad_norm_max`** — sanity check. Should stay comfortably under `max_grad_norm: 0.2` (the
  configured clip threshold) throughout a healthy run. Consistently near/at that threshold is
  a sign of instability from whatever you just changed.
- **`sdpo_loss_max`** — **known false-alarm metric, read this carefully.** The *displayed*
  `sdpo_loss` in the raw log occasionally shows enormous values (has been seen up to ~1e36, and
  even large negative values) that do NOT reflect the actual optimized loss or a real gradient
  problem — `grad_norm` and the true backprop loss stay small and sane through these episodes.
  This was investigated at length (three independent tensor-level diagnostics on the per-position
  KL, the pre-aggregation weighted KL, and the per-rank final loss all came back clean) and the
  corruption was isolated to `compute_loss`'s `accelerator.gather_for_metrics(...).mean()`
  cross-rank averaging step or logging path, NOT to the SDPO math itself or to training dynamics.
  **Ignore isolated huge/negative spikes in `sdpo_loss_max` unless `grad_norm_max` is ALSO
  abnormal for the same run** — that combination would indicate a real problem worth
  investigating (and would be a genuinely new, worthwhile finding, distinct from the known
  cosmetic issue). A `sdpo_loss_last5_mean` that's a plausible-looking small number (not itself
  one of the spike values) is trustworthy.

If `parse_metrics.py` reports `CRASH_OR_NO_STEPS`, the run crashed before logging anything —
`tail -n 80 run.log` for the traceback.

## Logging results

Append one row per experiment to `research/results.tsv` (tab-separated; do NOT commit this file
— add it to `.git/info/exclude` or just leave it untracked):

```
commit	sdpo_loss	correctness	donor_frac	status	description
```

1. git commit hash (short, 7 chars) of the code state the run used
2. `sdpo_loss_last5_mean` from parse_metrics.py (use `999.0` for crashes)
3. `correctness_reward_mean`
4. `donor_frac_mean`
5. status: `keep`, `discard`, or `crash`
6. short text description of what this experiment tried

Example:
```
commit	sdpo_loss	correctness	donor_frac	status	description
a1b2c3d	0.0450	0.65	0.70	keep	baseline (current LOO-final + block-causality fix)
b2c3d4e	0.0390	0.68	0.71	keep	sd_jsd_beta 0.5 -> 0.3 (weight teacher less)
c3d4e5f	0.1200	0.40	0.35	discard	sd_train_threshold 0.9 -> 0.5 (donors got noisier, hurt correctness)
d4e5f6g	999.0	0.0	0.0	crash	tried removing the future-block remask -> reintroduced NaNs under fast_dllm
```

## The experiment loop

LOOP FOREVER (after setup + baseline):

1. Check git state (branch/commit) and GPU state (`nvidia-smi` — confirm 4,5 are yours to use).
2. Form a hypothesis and edit `diffu_sdpo_trainer.py` and/or the yaml config.
3. `git add -A && git commit -m "..."` (commit BEFORE running, so a crash never loses the diff).
4. `cd research && MAX_STEPS=25 bash run_experiment.sh > run.log 2>&1`
5. `python parse_metrics.py run.log`
6. If it crashed: `tail -n 80 run.log` for the traceback. Obvious/small fix (typo, shape
   mismatch) → fix and re-run on a NEW commit. Fundamentally broken idea → log `crash`, `git
   reset --hard HEAD~1` to discard, move to the next idea.
7. Compare `sdpo_loss_last5_mean` (and sanity-check `correctness_reward_mean`/`donor_frac_mean`
   didn't collapse) against the current best. If it's a genuine improvement: log `keep`, stay on
   this commit, and iterate further from here. If equal or worse: log `discard`, `git reset
   --hard HEAD~1` back to the previous best.
8. Go to 1.

**Rewinding**: prefer resetting exactly one commit back to the last known-good state. Don't
rewind multiple commits at once "to be safe" — if you're that unsure of recent history, look at
`git log`/`results.tsv` instead of guessing.

**Crashes and instability**: a run that produces `nan`/`inf` in `grad_norm` or crashes with a
shape error under `fast_dllm` block causality changes is a real signal — the block-restricted
remasking in `_sdpo_loss` has edge cases (e.g. `pos` near the last block, `valid_len` shorter
than one block) that are easy to get subtly wrong. Read the existing comments there before
"fixing" what might already be correct.

**Budget discipline**: if a run exceeds ~15 minutes wall clock (well beyond the expected 7-10
min for `MAX_STEPS=25`), kill it (`pkill -f research_loo_<tag>` or find the PID via `ps aux |
grep diffu_sdpo_train`) and treat it as a failure — something is hanging, not just slow.

**NEVER STOP.** Once the loop has begun, do not pause to ask "should I keep going?" or "is this
a good stopping point?" — the human is not watching this tmux session live. If you run out of
ideas: re-read `_sdpo_loss` and `SDPO_formulations.pdf` for an angle you haven't tried yet
(commitment teachers, feedback-conditioned teachers, different divergences, different chunking/
subsampling of which positions get a true LOO row vs. a cheaper proxy, donor-weighting schemes),
try combining two earlier near-misses, or try a more structurally different change. The loop
runs until the human interrupts you (e.g. attaches to the tmux session and says stop), period.

## Kickoff

Paste this to your agent once you're in the `tmux` session, inside `~/dSDPO/diffu-grpo/research`:

```
Read research_loo.md in full, then work through the Setup section with me. Once setup is
confirmed, run the baseline experiment and start the autonomous loop. Remember: GPUs 4 and 5
ONLY, never touch a running job you didn't start, and once the loop begins, do not stop to ask
for permission to continue.
```
