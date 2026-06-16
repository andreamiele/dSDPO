#!/usr/bin/env python3
"""Fixed-step (low_confidence) GSM8K T-sweep comparison: baseline vs distilled checkpoints.

Accuracy at T in {64,128,256}, L=256, for:
  baseline LLaDA-8B-Instruct   (eval_results/llada_instruct_baseline)
  SD-JSD mid-train ckpt-2000   (eval_results/sd185251_ckpt2000)
  SD-JSD final     ckpt-3736   (eval_results/sd185251_ckpt3736)
Answers: is the final checkpoint better or worse than the mid-training one?
"""
import contextlib
import glob
import io
import re

from parse_and_get_acc import aggregate_results

T_LIST = [64, 128, 256]
ROWS = [
    ("baseline", "eval_results/llada_instruct_baseline"),
    ("ckpt2000", "eval_results/sd185251_ckpt2000"),
    ("ckpt3736", "eval_results/sd185251_ckpt3736"),
]


def acc(d):
    if not glob.glob(f"{d}/*_generations.json"):
        return None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        aggregate_results(directory=d)
    m = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
    return float(m.group(1)) if m else None


def main():
    print(f"{'T':>5} | " + " | ".join(f"{lab+' acc%':>14}" for lab, _ in ROWS))
    print("-" * (7 + 17 * len(ROWS)))
    for t in T_LIST:
        cells = []
        for _, base in ROWS:
            a = acc(f"{base}/T{t}")
            cells.append(f"{a:>14.2f}" if a is not None else f"{'-':>14}")
        print(f"{t:>5} | " + " | ".join(cells))
    print("=" * (7 + 17 * len(ROWS)))
    print("(fixed-step low_confidence; NFE == T. Higher acc = better checkpoint at that T.)")


if __name__ == "__main__":
    main()
