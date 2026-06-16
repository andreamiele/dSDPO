#!/usr/bin/env python3
"""Fast-dLLM comparison at thr {0.6,0.7,0.8,0.9} -- accuracy + mean NFE:
  baseline LLaDA-8B-Instruct
  SD-JSD (trust-region) FINAL ckpt-3736   [run 185251]
  SD-JSD (NO trust-region) MID ckpt-2000  [run 185966]   <- new
"""
import contextlib
import glob
import io
import json
import re

from parse_and_get_acc import aggregate_results

THRESHOLDS = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
COLS = [
    ("baseline", "eval_results/fastdllm/baseline"),
    ("185251 final-3736", "eval_results/fastdllm/ckpt3736"),
    ("185966 mid-2000", "eval_results/fastdllm/sd185966_ckpt2000"),
]


def acc(d):
    if not glob.glob(f"{d}/*_generations.json"):
        return None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        aggregate_results(directory=d)
    m = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
    return float(m.group(1)) if m else None


def nfe(d):
    ns = [g["nfe"] for fp in glob.glob(f"{d}/*_generations.json")
          for g in json.load(open(fp))["generations"] if g.get("nfe") is not None]
    return (sum(ns) / len(ns)) if ns else None


def cell(d):
    a, n = acc(d), nfe(d)
    return f"{a:5.2f} / {n:4.1f}" if a is not None else f"{'-':^12}"


def main():
    hdr = f"{'thr':>4} | " + " | ".join(f"{lab:^18}" for lab, _ in COLS)
    print(hdr)
    print("-" * len(hdr))
    for thr in THRESHOLDS:
        cells = [f"{cell(f'{base}/thr{thr}'):^18}" for _, base in COLS]
        print(f"{thr:>4} | " + " | ".join(cells))
    print("=" * len(hdr))
    print("(cells = accuracy% / mean-NFE)")


if __name__ == "__main__":
    main()
