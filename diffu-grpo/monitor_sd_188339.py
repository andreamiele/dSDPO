#!/usr/bin/env python3
"""Read-only monitor for the ON-POLICY L=128/GSM8K control (SLURM job 188339).

Same recipe as 186911 (L=128 GSM8K, fast_dllm thr0.9, JSD, no-TR, robust reward) EXCEPT
num_iterations=1 + sd_mc_samples=4: one ON-policy gradient update per generation that averages 4
MC timestep draws, vs 186911 reusing one generation across 4 OFF-policy inner updates. Question:
does removing the off-policy data-reuse change training health / reward vs 186911? Compare at
matched global_step (ck1000/ck2000).

GSM8K log keys (differ from the MATH monitor): correctness_reward_func ({0,2}, the SD weight under
sd_raw_rewards), plus xmlcount/format. L=128 canvas BINDS (no rigidification concern, unlike L=256),
so the headline here is reward health + collapse, NOT length. completion_length cap = 128.

Read-only: parses the .out log and queries SLURM. No writes, no training-state mutation.
"""
import ast
import glob
import os
import subprocess

JOB_ID = "188339"
_DIR = "/home/mjazbec/dSDPO/diffu-grpo"
CAP = 128.0  # max_completion_length


def out_path():
    cands = glob.glob(os.path.join(_DIR, f"sd_L128robust_onpolicy_{JOB_ID}.out"))
    if not cands:
        cands = glob.glob(os.path.join(_DIR, f"*{JOB_ID}.out"))
    return max(cands, key=os.path.getmtime) if cands else os.path.join(_DIR, f"sd_L128robust_onpolicy_{JOB_ID}.out")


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
    print(f"=== SD on-policy L128/GSM8K monitor (job {JOB_ID}) ===")
    print(f"logfile     : {os.path.basename(path)}")
    print(f"job state   : {state}")
    print(f"gen rows    : {n}")

    if state.startswith("PENDING") or state.startswith("UNKNOWN"):
        print("verdict     : PENDING (queued -- node full; will start when 2 GPUs free)")
        return

    if n < 15:
        print("verdict     : TOO EARLY (need >=15 rows to judge)")
        if rows:
            d = rows[-1]
            print(f"latest      : reward={get(d,'reward'):.2f} "
                  f"corr={get(d,'rewards/correctness_reward_func'):.2f} "
                  f"xml={get(d,'rewards/xmlcount_reward_func'):.3f} "
                  f"comp_len={get(d,'completion_length'):.0f} nfe={get(d,'nfe'):.0f} "
                  f"epoch={d.get('epoch')}")
        return

    reward = [get(d, "reward") for d in rows]
    corr = [get(d, "rewards/correctness_reward_func") for d in rows]
    xml = [get(d, "rewards/xmlcount_reward_func") for d in rows]
    clen = [get(d, "completion_length") for d in rows]
    nfe = [get(d, "nfe") for d in rows]
    dead = [get(d, "sd_dead_rollout_frac") for d in rows]
    swt = [get(d, "sd_weight_mean") for d in rows]
    gnorm = [get(d, "grad_norm") for d in rows]
    epoch = rows[-1].get("epoch")

    peak = max(reward)
    peak_i = reward.index(peak)
    w = min(50, max(10, n // 5))
    rr, rc, rx = mean(reward[-w:]), mean(corr[-w:]), mean(xml[-w:])
    rl, rn, rd = mean(clen[-w:]), mean(nfe[-w:]), mean(dead[-w:])
    zero_recent = sum(1 for g in gnorm[-20:] if g == 0.0)

    # Smoothed (window-mean) peak for the decay test -- a lone spike shouldn't trip "decayed".
    roll = [mean(reward[i:i + w]) for i in range(0, max(1, n - w + 1))]
    peak_sm = max(roll)
    peak_sm_end = roll.index(peak_sm) + w - 1
    gens_since_peak_sm = (n - 1) - peak_sm_end
    decayed = rr < 0.7 * peak_sm and gens_since_peak_sm > 30

    print(f"epoch       : {epoch}")
    print(f"peak reward : spike {peak:.2f}@gen{peak_i} (corr {corr[peak_i]:.2f}) | "
          f"smoothed {peak_sm:.2f} ({gens_since_peak_sm} gens ago)")
    print(f"recent[-{w}] : reward {rr:.2f}  corr {rc:.2f}  xmlcount {rx:.3f}")
    print(f"comp_len    : recent {rl:.0f} (cap {CAP:.0f})   nfe {rn:.0f}   "
          f"sd_dead_frac {rd:.2f}   sd_weight {mean(swt[-w:]):.2f}")
    print(f"zero-grad in last 20 rows: {zero_recent}")

    # Collapse (the SD failure mode): correctness/SD-weight starved, degenerate format, or hard
    # zero-grad death. At L=128 length isn't the failure axis (canvas binds).
    collapse = (zero_recent >= 15) or (rc < 0.15 and peak > 1.0) or (rx < 0.02 and rr < 0.6 * peak)
    warn = (not collapse) and (decayed or rx < 0.05 or rd > 0.6)
    verdict = "COLLAPSED" if collapse else ("WARNING" if warn else "HEALTHY")
    print(f"verdict     : {verdict}")

    flags = []
    if zero_recent >= 15:
        flags.append("persistent zero-grad (hard death)")
    if rc < 0.15 and peak > 1.0:
        flags.append(f"correctness collapsed ({rc:.2f})")
    if rx < 0.05:
        flags.append(f"xmlcount low ({rx:.3f}) -> degenerate format")
    if rd > 0.6:
        flags.append(f"high dead-rollout frac ({rd:.2f}) -> SD starving")
    if decayed:
        flags.append(f"reward decayed (recent {rr:.2f} vs smoothed peak {peak_sm:.2f})")
    if flags:
        print("flags       : " + "; ".join(flags))


if __name__ == "__main__":
    main()
