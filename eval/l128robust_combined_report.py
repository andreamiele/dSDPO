#!/usr/bin/env python3
"""L=128 robust-reward run (186911) report: 3-way fast_dllm thr-sweep comparison at ck1000 and
ck2000, all eval'd at L=256 gen_length. Isolates the robust eval-matched correctness reward at
L=128 (vs 186544's strict exact-match) and situates it against the L=256 robust run (186720):
  186544  -- L=128 train, STRICT reward   (baseline)
  186911  -- L=128 train, ROBUST reward   (the new run; single knob vs 186544)
  186720  -- L=256 train, ROBUST reward   (changed length+reward at once)
Reports acc% / mean-NFE per threshold + mean effective completion length @thr0.9 (tiktoken proxy;
baseline ~210). Missing cells print '-', so safe to run mid-sweep. One report module (main) so a
single eval job + single monitor delivers both checkpoints.
"""
import contextlib
import glob
import io
import json
import re

import numpy as np

from parse_and_get_acc import aggregate_results, count_effective_tokens

THRESHOLDS = [0.6, 0.7, 0.8, 0.9, 0.95]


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


def table(title, cols):
    hdr = f"{'thr':>4} | " + " | ".join(f"{lab:^28}" for lab, _ in cols)
    print(title)
    print(hdr)
    print("-" * len(hdr))
    for thr in THRESHOLDS:
        cells = [f"{cell(f'{base}/thr{thr}'):^28}" for _, base in cols]
        print(f"{thr:>4} | " + " | ".join(cells))
    print("-" * len(hdr))
    lens = [eff_len(f"{base}/thr0.9") for _, base in cols]
    lc = [f"{l:6.1f}" if l is not None else f"{'-':^6}" for l in lens]
    print(f"{'len':>4} | " + " | ".join(f"{('mean eff len @0.9 = ' + x):^28}" for x in lc))
    print("=" * len(hdr))
    print("(acc% / mean-NFE; all eval L=256 fast_dllm. len = tiktoken proxy; baseline ~210)\n")


def main():
    print("### ck1000 (epoch ~0.27) -- L=128 strict vs L=128 robust vs L=256 robust ###")
    table("", [
        ("186544 ck1000 (L128 strict)", "eval_results/fastdllm/sd186544_ckpt1000"),
        ("186911 ck1000 (L128 robust)", "eval_results/fastdllm/sd186911_ckpt1000"),
        ("186720 ck1000 (L256 robust)", "eval_results/fastdllm/sd186720_ckpt1000"),
    ])
    print("### ck2000 (matched verdict) -- L=128 strict vs L=128 robust vs L=256 robust ###")
    table("", [
        ("186544 ck2000 (L128 strict)", "eval_results/fastdllm/sd186544_ckpt2000"),
        ("186911 ck2000 (L128 robust)", "eval_results/fastdllm/sd186911_ckpt2000"),
        ("186720 ck2000 (L256 robust)", "eval_results/fastdllm/sd186720_ckpt2000"),
    ])


if __name__ == "__main__":
    main()
