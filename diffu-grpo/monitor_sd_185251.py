#!/usr/bin/env python3
"""Read-only collapse monitor for the JSD self-distillation run (SLURM job 185251).

Parses the training .out log and queries SLURM, then prints a verdict. No writes,
no training-state mutation. Heuristic thresholds are calibrated against the prior
reverse-KL run 185054, which collapsed: healthy xmlcount ~+0.12, completion_length
~120, reward peaked ~2.4 then decayed to ~0.5 with degenerate repeated <reasoning>.
"""
import ast
import os
import subprocess

JOB_ID = "185251"
OUT = "/home/mjazbec/dSDPO/diffu-grpo/self_distill_185251.out"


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


def main():
    state = job_state(JOB_ID)
    rows = parse_rows(OUT)
    n = len(rows)
    print(f"=== SD-JSD monitor (job {JOB_ID}) ===")
    print(f"job state   : {state}")
    print(f"gen rows    : {n}")

    if n < 15:
        print("verdict     : TOO EARLY (need >=15 generation rows to judge)")
        if rows:
            d = rows[-1]
            print(f"latest      : reward={d['reward']:.2f} "
                  f"corr={d['rewards/correctness_reward_func']:.2f} "
                  f"comp_len={d['completion_length']:.0f} "
                  f"xml={d['rewards/xmlcount_reward_func']:.3f} epoch={d.get('epoch')}")
        return

    reward = [d["reward"] for d in rows]
    corr = [d["rewards/correctness_reward_func"] for d in rows]
    xml = [d["rewards/xmlcount_reward_func"] for d in rows]
    clen = [d["completion_length"] for d in rows]
    gnorm = [d.get("grad_norm", 0.0) for d in rows]
    epoch = rows[-1].get("epoch")

    peak = max(reward)
    peak_i = reward.index(peak)
    gens_since_peak = n - 1 - peak_i
    w = min(50, max(10, n // 5))
    rr, rc, rx, rl = mean(reward[-w:]), mean(corr[-w:]), mean(xml[-w:]), mean(clen[-w:])
    zero_recent = sum(1 for g in gnorm[-20:] if g == 0.0)

    print(f"epoch       : {epoch}")
    print(f"peak reward : {peak:.2f} (corr {corr[peak_i]:.2f}) at gen {peak_i}"
          f"  | gens since peak: {gens_since_peak}")
    print(f"recent[-{w}] : reward {rr:.2f}  corr {rc:.2f}  "
          f"xmlcount {rx:.3f}  comp_len {rl:.0f}")
    print(f"min comp_len: {min(clen):.0f}   zero-grad in last 20 rows: {zero_recent}")

    collapse = (zero_recent >= 15) or (rx < 0.02 and rr < 0.6 * peak) or (rr < 0.4 and peak > 1.0)
    warn = (not collapse) and (
        (rr < 0.7 * peak and gens_since_peak > 30) or rx < 0.05 or rl < 85
    )
    verdict = "COLLAPSED" if collapse else ("WARNING" if warn else "HEALTHY")
    print(f"verdict     : {verdict}")

    flags = []
    if zero_recent >= 15:
        flags.append("persistent zero-grad (hard death)")
    if rx < 0.05:
        flags.append(f"xmlcount low ({rx:.3f}) -> degenerate format")
    if rr < 0.7 * peak and gens_since_peak > 30:
        flags.append(f"reward decayed (recent {rr:.2f} vs peak {peak:.2f})")
    if rl < 85:
        flags.append(f"completion_length low ({rl:.0f}) -> CoT truncation")
    if flags:
        print("flags       : " + "; ".join(flags))


if __name__ == "__main__":
    main()
