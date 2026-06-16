#!/usr/bin/env python3
"""Summarize the Fast-dLLM threshold sweep: accuracy AND mean NFE per (model, threshold).

Reads eval_results/fastdllm/{baseline,ckpt2000}/thr{0.6,0.7,0.8,0.9}/*_generations.json.
Accuracy via parse_and_get_acc.aggregate_results; NFE = mean per-example denoising steps.
"""
import contextlib
import glob
import io
import json
import os
import re

from parse_and_get_acc import aggregate_results

BASE = "eval_results/fastdllm"
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def accuracy(d):
    if not glob.glob(f"{d}/*_generations.json"):
        return None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        aggregate_results(directory=d)
    m = re.search(r"([0-9]+\.[0-9]+)%", buf.getvalue())
    return float(m.group(1)) if m else None


def mean_nfe(d):
    nfes = []
    for fp in glob.glob(f"{d}/*_generations.json"):
        j = json.load(open(fp))
        nfes += [g["nfe"] for g in j["generations"]]
    return (sum(nfes) / len(nfes)) if nfes else None


def cell(x, p=".2f"):
    return f"{x:{p}}" if x is not None else "  -  "


def main():
    print(f"{'thr':>5} | {'base acc%':>9} {'base NFE':>9} | {'ckpt acc%':>9} {'ckpt NFE':>9}")
    print("-" * 56)
    for thr in THRESHOLDS:
        bd = f"{BASE}/baseline/thr{thr}"
        cd = f"{BASE}/ckpt3736/thr{thr}"
        ba, bn = accuracy(bd), mean_nfe(bd)
        ca, cn = accuracy(cd), mean_nfe(cd)
        print(f"{thr:>5} | {cell(ba):>9} {cell(bn, '.1f'):>9} | {cell(ca):>9} {cell(cn, '.1f'):>9}")
    print("=" * 56)
    print("(NFE = mean per-example denoising forward passes; lower = cheaper inference)")


if __name__ == "__main__":
    main()
