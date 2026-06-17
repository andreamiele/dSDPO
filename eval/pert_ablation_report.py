#!/usr/bin/env python3
"""Per-rollout-t ablation: fast_dllm thr-sweep, ck2000, both arms (same seed/config/objective;
only the SD-loss timestep sampler differs).
  186544 ck2000 -- sd_per_rollout_t = FALSE (baseline; uniform t ~ U[0,T))
  186686 ck2000 -- sd_per_rollout_t = TRUE  (per-rollout valid-step sampling)
acc% / mean-NFE per threshold. Missing cells print '-', so safe to run mid-sweep.
"""
import contextlib
import glob
import io
import json
import re

from parse_and_get_acc import aggregate_results

THRESHOLDS = [0.6, 0.7, 0.8, 0.9, 0.95]
COLS = [
    ("186544 ck2000 (per_rollout_t=F)", "eval_results/fastdllm/sd186544_ckpt2000"),
    ("186686 ck2000 (per_rollout_t=T)", "eval_results/fastdllm/sd186686_ckpt2000"),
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
    return f"{a:5.2f} / {n:4.1f}" if a is not None else f"{'-':^11}"


def main():
    hdr = f"{'thr':>4} | " + " | ".join(f"{lab:^32}" for lab, _ in COLS)
    print(hdr)
    print("-" * len(hdr))
    for thr in THRESHOLDS:
        cells = [f"{cell(f'{base}/thr{thr}'):^32}" for _, base in COLS]
        print(f"{thr:>4} | " + " | ".join(cells))
    print("=" * len(hdr))
    print("(acc% / mean-NFE; fast_dllm eval decoder L=256. F vs T = per-rollout-t sampler off/on)")


if __name__ == "__main__":
    main()
