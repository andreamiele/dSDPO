#!/usr/bin/env python3
"""dParallel (Zigeng/dParallel-LLaDA-8B-instruct) GSM8K Pareto: accuracy% / mean-NFE
per threshold, for both decoders evaluated in OUR harness:
  confidence-threshold (fast_dllm)        -> eval_results/fastdllm/dparallel/thr*
  entropy-threshold (dParallel native)    -> eval_results/fastdllm/dparallel_entropy/thr*
Missing dirs print as '-', so it is safe to run mid-sweep.
"""
import contextlib
import glob
import io
import json
import re

from parse_and_get_acc import aggregate_results

SWEEPS = [
    ("confidence (fast_dllm)", "eval_results/fastdllm/dparallel", [0.7, 0.8, 0.9, 0.95]),
    ("entropy (dParallel native)", "eval_results/fastdllm/dparallel_entropy", [0.3, 0.5, 0.7, 1.0]),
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


def main():
    for label, base, thrs in SWEEPS:
        print(f"\n== dParallel {label} ==")
        print(f"{'thr':>6} | {'acc%':>7} | {'mean-NFE':>8}")
        print("-" * 30)
        for t in thrs:
            d = f"{base}/thr{t}"
            a, n = acc(d), nfe(d)
            ac = f"{a:6.2f}" if a is not None else "   -  "
            nc = f"{n:6.1f}" if n is not None else "   -  "
            print(f"{t:>6} | {ac:>7} | {nc:>8}")
    print("\n(acc% via boxed/<answer> extraction; NFE = mean per-example denoising steps)")


if __name__ == "__main__":
    main()
