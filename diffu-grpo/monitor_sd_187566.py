#!/usr/bin/env python3
"""Read-only monitor for the L=256 / MATH self-distillation run (SLURM job 187566).

Repeats 186911's recipe (fast_dllm thr0.9, JSD, no-TR, sd_raw_rewards) but trains on the FULL
Hendrycks MATH train (~7.5K, disjoint from MATH-500 eval) at L=256. Hypothesis under test:
"match the canvas to the task -> no length collapse". GSM8K-L256 mode-collapsed because 256 >>
~210 natural answer length (slack +46); MATH answers run ~236 tok, so 256 is the RIGHT canvas
and SD should NOT rigidify the length distribution.

What to watch (MATH log keys differ from GSM8K -- no xmlcount, correctness is *_math):
  reward        = correctness_reward_func_math (is_equiv, {0,2}) + boxed_and_answer_tags_format.
  completion_length -- the headline signal. GSM8K-L256 RATCHETED 227 -> ~254 (rigidification).
                  MATH starts ~250 already (hard problems fill the canvas). The collapse signature
                  here is a SUSTAINED PIN at the 256 cap (mean creeping to >=254 and flattening) with
                  correctness NOT improving -- i.e. length growth that buys no accuracy. A mean that
                  stays in a band below the cap (room to be adaptive) is the healthy outcome.
  sd_dead_rollout_frac -- frac of rollouts with no usable SD signal; ->1 sustained == SD starving.
  sd_weight_mean -- mean correctness-based SD weight (sd_raw_rewards); tracks correctness*2 -> 0 == bad.

Read-only: parses the .out log and queries SLURM. No writes, no training-state mutation.
"""
import ast
import glob
import os
import subprocess

JOB_ID = "187566"
# run_self_distill.sh writes %x_%j.out as sd_fastdllm_L256_math_<jobid>.out in diffu-grpo/
_DIR = "/home/mjazbec/dSDPO/diffu-grpo"
CAP = 256.0  # max_completion_length


def out_path():
    cands = glob.glob(os.path.join(_DIR, f"sd_fastdllm_L256_math_{JOB_ID}.out"))
    if not cands:
        cands = glob.glob(os.path.join(_DIR, f"*{JOB_ID}.out"))
    return max(cands, key=os.path.getmtime) if cands else os.path.join(_DIR, f"sd_fastdllm_L256_math_{JOB_ID}.out")


def job_state(job_id):
    try:
        r = subprocess.run(["squeue", "-j", job_id, "-h", "-o", "%T %M %N"],
                           capture_output=True, text=True, timeout=30)
        if r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    try:
        r = subprocess.run(["sacct", "-j", job_id, "-n", "-P", "-o", "State,Elapsed"],
                           capture_output=True, text=True, timeout=30)
        lines = [l for l in r.stdout.strip().splitlines() if l]
        if lines:
            return lines[0].replace("|", " ")
    except Exception:
        pass
    return "UNKNOWN (squeue/sacct gave nothing)"


def parse_rows(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("{'loss'") and "'reward'" in s and "'completion_length'" in s:
                try:
                    rows.append(ast.literal_eval(s))
                except Exception:
                    pass
    return rows


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def get(d, *keys, default=0.0):
    for k in keys:
        if k in d:
            return d[k]
    return default


def main():
    path = out_path()
    state = job_state(JOB_ID)
    rows = parse_rows(path)
    n = len(rows)
    print(f"=== SD MATH/L256 monitor (job {JOB_ID}) ===")
    print(f"logfile     : {os.path.basename(path)}")
    print(f"job state   : {state}")
    print(f"gen rows    : {n}")

    if n < 15:
        print("verdict     : TOO EARLY (need >=15 rows to judge)")
        if rows:
            d = rows[-1]
            print(f"latest      : reward={get(d,'reward'):.2f} "
                  f"corr={get(d,'rewards/correctness_reward_func_math'):.2f} "
                  f"fmt={get(d,'rewards/boxed_and_answer_tags_format_reward'):.2f} "
                  f"comp_len={get(d,'completion_length'):.0f} nfe={get(d,'nfe'):.0f} "
                  f"epoch={d.get('epoch')}")
        return

    reward = [get(d, "reward") for d in rows]
    corr = [get(d, "rewards/correctness_reward_func_math") for d in rows]
    fmt = [get(d, "rewards/boxed_and_answer_tags_format_reward") for d in rows]
    clen = [get(d, "completion_length") for d in rows]
    nfe = [get(d, "nfe") for d in rows]
    dead = [get(d, "sd_dead_rollout_frac") for d in rows]
    swt = [get(d, "sd_weight_mean") for d in rows]
    gnorm = [get(d, "grad_norm") for d in rows]
    epoch = rows[-1].get("epoch")

    peak = max(reward)            # single-batch max (noisy spike) -- shown for reference only
    peak_i = reward.index(peak)
    gens_since_peak = n - 1 - peak_i
    w = min(50, max(10, n // 5))
    rr, rc, rf = mean(reward[-w:]), mean(corr[-w:]), mean(fmt[-w:])
    rl, rn, rd = mean(clen[-w:]), mean(nfe[-w:]), mean(dead[-w:])
    early_l = mean(clen[:w])
    zero_recent = sum(1 for g in gnorm[-20:] if g == 0.0)

    # Smoothed peak: max over the rolling window-mean of reward. The decay test compares the
    # recent window-mean (rr) against THIS, not the single-batch max -- otherwise a lone spike
    # (e.g. one gen at 2.09 in an otherwise-stable 1.2-1.4 band) makes 0.7*peak unreachable and
    # the "reward decayed" flag fires every tick on perfectly healthy training. Mean-vs-mean.
    roll = [mean(reward[i:i + w]) for i in range(0, max(1, n - w + 1))]
    peak_sm = max(roll)
    peak_sm_end = roll.index(peak_sm) + w - 1      # row index where that best window ends
    gens_since_peak_sm = (n - 1) - peak_sm_end
    decayed = rr < 0.7 * peak_sm and gens_since_peak_sm > 30

    print(f"epoch       : {epoch}")
    print(f"peak reward : spike {peak:.2f}@gen{peak_i} (corr {corr[peak_i]:.2f}) | "
          f"smoothed {peak_sm:.2f} (window-mean, {gens_since_peak_sm} gens ago)")
    print(f"recent[-{w}] : reward {rr:.2f}  corr_math {rc:.2f}  fmt {rf:.2f}")
    print(f"comp_len    : early[:{w}] {early_l:.0f} -> recent {rl:.0f} "
          f"(cap {CAP:.0f}, drift {rl-early_l:+.0f})")
    print(f"nfe/dead    : nfe {rn:.0f}  sd_dead_frac {rd:.2f}  sd_weight {mean(swt[-w:]):.2f}")
    print(f"zero-grad in last 20 rows: {zero_recent}")

    # Collapse: SD signal starved (correctness/weight -> 0) or hard zero-grad death.
    collapse = (zero_recent >= 15) or (rc < 0.10 and peak > 0.8) or (rd > 0.95)
    # Length rigidification: mean pinned at the cap AND not buying correctness vs the peak.
    pinned = rl >= CAP - 3 and (rl - early_l) > 4 and rc <= corr[peak_i] + 1e-6
    warn = (not collapse) and (decayed or pinned or rd > 0.6)
    verdict = "COLLAPSED" if collapse else ("WARNING" if warn else "HEALTHY")
    print(f"verdict     : {verdict}")

    flags = []
    if zero_recent >= 15:
        flags.append("persistent zero-grad (hard death)")
    if rc < 0.10 and peak > 0.8:
        flags.append(f"correctness_math collapsed ({rc:.2f})")
    if rd > 0.6:
        flags.append(f"high dead-rollout frac ({rd:.2f}) -> SD starving")
    if pinned:
        flags.append(f"comp_len pinned at cap ({rl:.0f}/{CAP:.0f}) w/o accuracy gain -> rigidification")
    if decayed:
        flags.append(f"reward decayed (recent {rr:.2f} vs smoothed peak {peak_sm:.2f})")
    if flags:
        print("flags       : " + "; ".join(flags))


if __name__ == "__main__":
    main()
