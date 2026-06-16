#!/usr/bin/env python3
"""Fixed-step (low_confidence) GSM8K T-sweep, 4-way accuracy comparison:
  baseline LLaDA-8B-Instruct
  SD-JSD (trust-region) ckpt-2000  [185251, the 'good' reference]
  SD-JSD (trust-region) ckpt-3736  [185251, over-trained final]
  SD-JSD (NO trust-region) ckpt-2000 [185966]  <- does it recover 185251 ckpt-2000?
"""
import contextlib
import glob
import io
import re

from parse_and_get_acc import aggregate_results

T_LIST = [64, 128, 256]
COLS = [
    ("baseline", "eval_results/llada_instruct_baseline"),
    ("185251 ck2000", "eval_results/sd185251_ckpt2000"),
    ("185251 ck3736", "eval_results/sd185251_ckpt3736"),
    ("185966 ck2000", "eval_results/sd185966_ckpt2000"),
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
    hdr = f"{'T':>4} | " + " | ".join(f"{lab:^14}" for lab, _ in COLS)
    print(hdr)
    print("-" * len(hdr))
    for t in T_LIST:
        cells = []
        for _, base in COLS:
            a = acc(f"{base}/T{t}")
            cells.append(f"{a:^14.2f}" if a is not None else f"{'-':^14}")
        print(f"{t:>4} | " + " | ".join(cells))
    print("=" * len(hdr))
    print("(fixed-step low_confidence; NFE == T. acc%)")


if __name__ == "__main__":
    main()
