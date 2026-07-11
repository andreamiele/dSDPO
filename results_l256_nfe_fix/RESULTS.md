# Fixing the GSM8K L=256 self-distillation regression (NFE recovery)

Branch: `l256-nfe-fix` (off `fast-dllm-self-distill`). Cluster: 8×H200 (single node).
All runs: LLaDA-8B-Instruct, fast-dLLM confidence decoder, block_length 32, JSD, no trust-region.

## TL;DR

The HANDOFF §4 open problem was that **L=128-trained checkpoints beat L=256 on GSM8K** even
though eval uses L=256, and it declared the L=256 collapse *"fundamental to SD self-sharpening
under a loose canvas … all [loss-masking] fixes failed."*

We (1) **reproduced** the regression exactly, (2) found it is **not** fundamental — a
one-line-of-mechanism change (`sd_raw_rewards: false`) restores accuracy and length-variance,
and (3) built a **new lever, `sd_length_penalty`, that recovers the L=128-style fast NFE at
L=256 training** — matching / slightly beating the L=128 frontier in the cheap-decoding regime.

| L=256 recipe (GSM8K, ck2000 unless noted) | best cheap point (NFE / acc) | eff-len | length CV |
|---|---|---|---|
| raw-reward (BROKEN, = 186720) | 33 NFE / 66% (capped) | 225 (pinned) | 0.07 (collapsed) |
| advantage (`sd_raw_rewards: false`) | 40 NFE / 76.5% | 177 | 0.29 |
| **length-graded (`sd_length_penalty: 1.0`) ck1500** | **24 NFE / 76.7%** | 121 | 0.30 |
| L=128 reference (186911 ck2000) | 30 NFE / 76.0% | 131 | ~0.32 |

**The length-graded L=256 run reaches 76.7% at 24 NFE, where L=128 needs ~30 NFE and base ~52.**
See `plots/03_lengrade_recovers_L128_frontier.png`.

---

## The mechanism (why it broke, and the two fixes)

NFE under fast-dLLM is set by **tokens committed per forward pass** (model confidence), *not*
answer length. The SD objective distills the confident late-trajectory "commitment softmax" back
onto noisy early steps — this **sharpening** is what raises per-pass confidence and compresses NFE.

- **`sd_raw_rewards: true` (default / BROKEN at L=256):** the SD weight is the raw correctness
  reward {0,2}, so **only correct rollouts** are distilled. When canvas (256) ≫ natural answer
  (~130), correct rollouts skew **long** → the model sharpens toward long canvas-filling decoding
  → length ratchets to the cap (CV collapses 0.32→0.07) and it confidently fills the slack with
  wrong tokens → accuracy caps at ~66%. (Reproduces 186720 exactly.)
  *Root cause is **selection bias**, not EOS self-sharpening — which is why the HANDOFF's
  masking fixes (`sd_exclude_eos`, `sd_include_padding`, trust-region) all failed: they don't
  change which rollouts are distilled.*

- **`sd_raw_rewards: false` (advantage):** SD weight = signed group-relative advantage. Over-long
  wrong rollouts get a **negative** (anti-distillation) gradient → collapse fixed, accuracy
  recovered to ~82%, length adaptive (CV→0.29). **But** mean-centering makes the average weight
  ≈0, which **kills the sharpening** → NFE balloons (~57 vs broken's ~28). Accurate but slow.

- **`sd_length_penalty` (the NFE fix):** keep `sd_raw_rewards: true` (so the sharpening — hence
  low NFE — survives) but **grade the {0,2} weight down for over-long rollouts** so the model
  sharpens toward **short-correct** instead of any-correct. This recreates the L=128 "tight
  canvas" condition via the reward. Result: low NFE **and** high accuracy **and** adaptive length.
  (Caveat: like the broken run it over-sharpens with more training — best checkpoint is early;
  ck1500 > ck2000. A `max_steps=1000` re-run to capture ck500/ck1000 is in progress.)

---

## Code change

Two new config knobs (default `sd_length_penalty=0.0` is a **no-op** — byte-identical to before):

- `sd_length_penalty` (λ) and `sd_length_target` in `SelfDistillConfig`
  (`diffu-grpo/self_distill_train.py`).
- Grading applied to the per-rollout SD weight in
  `SelfDistillTrainer._generate_and_score_completions` (`diffu-grpo/self_distill_trainer.py`),
  right after the process-slice:

  ```
  factor = clamp(1 - λ · max(0, len − target) / (canvas − target), min=0)
  sd_weight = correctness{0,2} · factor          # only when sd_raw_rewards=true
  ```

  Factor is 1.0 up to `sd_length_target`, linearly → (1−λ) at the canvas cap, floored at 0
  (λ=1.0, target=160: len 160→1.0, 225→0.32, 256→0.0). Binary correctness for the accuracy
  metric is logged separately and unchanged; a `sd_length_factor` diagnostic is logged.

## How to run

```bash
cd diffu-grpo
# length-graded NFE fix (the recommended recipe):
CONFIG=slurm_scripts/self_distill_fastdllm_L256_lengrade.yaml \
RUN_PREFIX=sd_gsm8k_fastdllm_L256_lengrade \
CUDA_VISIBLE_DEVICES=0,1 bash run_self_distill.sh
```

Config files added (`diffu-grpo/slurm_scripts/`):
- `self_distill_fastdllm_L256_lengrade.yaml` — the fix (`sd_raw_rewards: true`,
  `sd_length_penalty: 1.0`, `sd_length_target: 160`).
- `self_distill_fastdllm_L256_lengrade_1000.yaml` — same, `max_steps: 1000` to keep the early
  (peak) checkpoints.
- `self_distill_fastdllm_L256_advantage.yaml` — the advantage variant (`sd_raw_rewards: false`).

Eval is the standard `eval/eval.py` fast_dllm threshold sweep (gen_length 256, block_length 32),
aggregated with `eval/parse_and_get_acc.py`. Per-threshold `(NFE, acc%, eff-len)` summaries for
every checkpoint are in `eval_summaries/`.

## Reconciliation with HANDOFF §4

- **Confirms:** the regression, the CV≈0.07 collapse signature, canvas-mismatch as the trigger,
  and that L=128 remains the simple practical choice.
- **Refutes:** *"fundamental … all fixes failed"* — the collapse is fixable by reward-reweighting
  (not masking), and length-grading recovers the speedup too.
- **Supersedes the mechanism:** the cause is **selection bias** (correct-only gating distills the
  skewed-long correct rollouts), not EOS self-sharpening.

## Plots

- `plots/01_broken_repro_and_mechanism.png` — faithful reproduction of 186720 + the length-ratchet
  / accuracy-decay training curves.
- `plots/02_advantage_fix_and_variance.png` — advantage fix: accuracy + length-variance recovered
  (CV 0.07→0.29) but no speedup.
- `plots/03_lengrade_recovers_L128_frontier.png` — **the headline**: length-graded L=256 lands on /
  above the L=128 fast frontier.
