#!/usr/bin/env python3
"""MATH-500 fast_dllm thr-sweep: base LLaDA-8B-Instruct vs 186911 (L=128 robust) ck1000.
Reports acc% / mean-NFE per threshold + mean effective completion length @thr0.9. MATH-500 is
graded with is_equiv (aggregate_results auto-dispatches on the "math_" filename prefix). Missing
cells print '-', so safe to run mid-sweep.
"""
import contextlib
import glob
import io
import json
import re

import numpy as np

from parse_and_get_acc import aggregate_results, count_effective_tokens

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
COLS = [
    ("base LLaDA-8B-Instruct", "eval_results/fastdllm_math/baseline"),
    ("186911 ck1000 (L128 robust)", "eval_results/fastdllm_math/sd186911_ckpt1000"),
    ("186911 ck2000 (L128 robust)", "eval_results/fastdllm_math/sd186911_ckpt2000"),
    ("185966 ck2000 (L128 no-TR)", "eval_results/fastdllm_math/sd185966_ckpt2000"),
    ("dParallel (confidence)", "eval_results/fastdllm_math/dparallel"),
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


def eff_len(d):
    out = []
    for fp in glob.glob(f"{d}/*_generations.json"):
        for g in json.load(open(fp))["generations"]:
            t = g.get("generations"); t = t[0] if isinstance(t, list) else t
            out.append(count_effective_tokens(t))
    return float(np.mean(out)) if out else None


def cell(d):
    a, n = acc(d), nfe(d)
    return f"{a:5.2f} / {n:4.1f}" if a is not None else f"{'-':^11}"


def main():
    hdr = f"{'thr':>4} | " + " | ".join(f"{lab:^28}" for lab, _ in COLS)
    print("### MATH-500 (fast_dllm, gen_len 256) -- base vs 186911 ck1000 (L=128 robust) ###")
    print(hdr)
    print("-" * len(hdr))
    for thr in THRESHOLDS:
        cells = [f"{cell(f'{base}/thr{thr}'):^28}" for _, base in COLS]
        print(f"{thr:>4} | " + " | ".join(cells))
    print("-" * len(hdr))
    lens = [eff_len(f"{base}/thr0.9") for _, base in COLS]
    lc = [f"{l:6.1f}" if l is not None else f"{'-':^6}" for l in lens]
    print(f"{'len':>4} | " + " | ".join(f"{('mean eff len @0.9 = ' + x):^28}" for x in lc))
    print("=" * len(hdr))
    print("(acc% / mean-NFE; MATH-500, is_equiv grading. len = tiktoken proxy)")


if __name__ == "__main__":
    main()
