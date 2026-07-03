#!/usr/bin/env python3
"""Summarize a run_experiment.sh log for the LOO-training autoresearch loop.

Equivalent of `grep "^val_bpb:" run.log` in the nanochat autoresearch repo, adapted to
diffu_sdpo_trainer.py's logging format: each HF Trainer log call prints a Python dict
literal (e.g. "{'loss': 0.0396, 'sdpo_loss': 0.0396, ...}") on its own line, and rollout
metrics (rewards, donor fraction) only appear on a subset of those lines (once per
gradient-accumulation window, not every micro-step).

Usage:
    python parse_metrics.py run.log
"""
import ast
import re
import sys

DICT_RE = re.compile(r"\{'loss':.*\}")


def parse_rows(path):
    rows = []
    with open(path, errors="ignore") as f:
        for line in f:
            m = DICT_RE.search(line)
            if not m:
                continue
            try:
                rows.append(ast.literal_eval(m.group(0)))
            except (ValueError, SyntaxError):
                continue
    return rows


def summarize(rows):
    if not rows:
        return None
    last = rows[-1]
    sdpo_losses = [r["sdpo_loss"] for r in rows if "sdpo_loss" in r]
    correctness = [r["rewards/correctness_reward_func"] for r in rows if "rewards/correctness_reward_func" in r]
    donor_frac = [r["sdpo_group_has_donor_frac"] for r in rows if "sdpo_group_has_donor_frac" in r]
    grad_norms = [r["grad_norm"] for r in rows if "grad_norm" in r]

    def fmt(xs, n=None):
        if not xs:
            return "n/a"
        tail = xs[-n:] if n else xs
        return f"{sum(tail) / len(tail):.4f}"

    return {
        "num_steps": len(rows),
        "final_epoch": last.get("epoch"),
        "sdpo_loss_first5_mean": fmt(sdpo_losses, 5) if len(sdpo_losses) >= 1 else "n/a",
        "sdpo_loss_last5_mean": fmt(sdpo_losses[-5:]) if sdpo_losses else "n/a",
        "sdpo_loss_max": f"{max(sdpo_losses):.4f}" if sdpo_losses else "n/a",
        "correctness_reward_mean": fmt(correctness),
        "donor_frac_mean": fmt(donor_frac),
        "grad_norm_max": f"{max(grad_norms):.4f}" if grad_norms else "n/a",
    }


def main():
    if len(sys.argv) != 2:
        print("usage: python parse_metrics.py <run.log>", file=sys.stderr)
        sys.exit(1)

    path = sys.argv[1]
    rows = parse_rows(path)
    summary = summarize(rows)

    if summary is None:
        print("CRASH_OR_NO_STEPS: no logged training rows found (check for a Traceback in the log)")
        sys.exit(1)

    print("--- experiment summary ---")
    for k, v in summary.items():
        print(f"{k}: {v}")

    # A simple, greppable one-liner for quick TSV logging.
    print(
        f"SUMMARY_LINE\tsteps={summary['num_steps']}"
        f"\tsdpo_loss_last5={summary['sdpo_loss_last5_mean']}"
        f"\tsdpo_loss_max={summary['sdpo_loss_max']}"
        f"\tcorrectness={summary['correctness_reward_mean']}"
        f"\tdonor_frac={summary['donor_frac_mean']}"
        f"\tgrad_norm_max={summary['grad_norm_max']}"
    )


if __name__ == "__main__":
    main()
