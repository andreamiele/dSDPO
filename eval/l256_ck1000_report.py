#!/usr/bin/env python3
"""L=256 vs L=128 (ck1000, epoch ~0.27): fast_dllm thr-sweep, ck2000, both eval'd at L=256.
Only the TRAINING completion length differs (256 removes the L=128 truncation that compressed
GSM8K CoTs). Reports acc% / mean-NFE per threshold, plus mean effective completion length
(does L=256 training decompress the model toward the baseline's ~210 tokens?).
  186544 ck1000 -- trained L=128
  186699 ck1000 -- trained L=256
Missing cells print '-', so safe to run mid-sweep.
"""
import contextlib
import glob
import io
import json
import re

import numpy as np

from parse_and_get_acc import aggregate_results, count_effective_tokens

THRESHOLDS = [0.6, 0.7, 0.8, 0.9, 0.95]
COLS = [
    ("186544 ck1000 (L=128 train)", "eval_results/fastdllm/sd186544_ckpt1000"),
    ("186720 ck1000 (L=256 robust)", "eval_results/fastdllm/sd186720_ckpt1000"),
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
    print(hdr)
    print("-" * len(hdr))
    for thr in THRESHOLDS:
        cells = [f"{cell(f'{base}/thr{thr}'):^28}" for _, base in COLS]
        print(f"{thr:>4} | " + " | ".join(cells))
    print("-" * len(hdr))
    lens = [eff_len(f"{base}/thr0.9") for _, base in COLS]
    lc = [f"{l:6.1f}" if l is not None else f"{'-':^6}" for l in lens]
    print(f"{'len':>4} | " + " | ".join(f"{('mean eff len @thr0.9 = ' + x):^28}" for x in lc))
    print("=" * len(hdr))
    print("(acc% / mean-NFE; both eval L=256 fast_dllm. len = tiktoken proxy; baseline ~210)")


if __name__ == "__main__":
    main()
