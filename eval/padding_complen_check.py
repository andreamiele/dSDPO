#!/usr/bin/env python3
"""Compare the training completion_length trajectory of 187251 (L=256 + sd_include_padding: true)
against 186720 (original, padding masked) at matched epochs. Tests whether including post-EOS
padding in the SD loss kills the length-ratchet (186720: 227 -> ~254 saturated by epoch ~0.27).
Single command -> safe for a cron. Prints the trajectory + a one-line verdict."""
import ast
import re

NEW = "/home/mjazbec/dSDPO/diffu-grpo/sd_fastdllm_L256_padding_187251.out"
ORIG = "/home/mjazbec/dSDPO/sd_fastdllm_L256_186720.out"


def parse(path):
    rows = []
    try:
        for line in open(path, errors="ignore"):
            m = re.search(r"\{'loss'.*\}", line)
            if not m:
                continue
            try:
                d = ast.literal_eval(m.group(0))
            except Exception:
                continue
            if "completion_length" in d:
                rows.append(d)
    except FileNotFoundError:
        pass
    return rows


new, orig = parse(NEW), parse(ORIG)
if not new:
    print("187251: no completion_length logged yet")
    raise SystemExit

ep = new[-1]["epoch"]
print(f"187251 (sd_include_padding): steps={len(new)}  epoch={ep:.3f}")


def at(rows, e):
    return min(rows, key=lambda r: abs(r["epoch"] - e))


print(f"{'epoch':>6} | {'187251 complen':>14} | {'186720 complen':>14}")
print("-" * 42)
for e in [0.0, 0.05, 0.10, 0.15, 0.20, 0.27, 0.35, 0.45]:
    if e > ep + 0.02:
        break
    a, b = at(new, e), at(orig, e)
    print(f"{e:>6.2f} | {a['completion_length']:>14.1f} | {b['completion_length']:>14.1f}")

recent = [r["completion_length"] for r in new[-12:]]
mean_recent = sum(recent) / len(recent)
# Fair comparison: 187251's smoothed complen vs 186720's smoothed complen at the SAME epoch
# (a +-0.03 window), not vs 186720's final saturated ~254.
orig_win = [r["completion_length"] for r in orig if abs(r["epoch"] - ep) < 0.03]
orig_now = sum(orig_win) / len(orig_win) if orig_win else at(orig, ep)["completion_length"]
print("-" * 42)
print(f"187251 recent-12 mean = {mean_recent:.1f}   vs   186720 @same epoch = {orig_now:.1f}   "
      f"(186720 saturates ~254 by epoch 0.27)")
if ep < 0.24:
    print(f"VERDICT: too early (epoch {ep:.2f}) -- need epoch ~0.27 for the clean read; "
          f"so far 187251 {'tracks' if abs(mean_recent-orig_now)<12 else ('< below' if mean_recent<orig_now else '> above')} 186720.")
elif mean_recent < orig_now - 12:
    print(f"VERDICT: SUPPRESSED -- 187251 {mean_recent:.0f} clearly < 186720 {orig_now:.0f} at same epoch. Padding fix working.")
elif mean_recent > 246:
    print(f"VERDICT: NOT suppressed -- 187251 ratcheted to ~{mean_recent:.0f} (canvas) like 186720. Fix did not help.")
else:
    print(f"VERDICT: tracking 186720 (no clear suppression) -- 187251 {mean_recent:.0f} vs 186720 {orig_now:.0f}.")
