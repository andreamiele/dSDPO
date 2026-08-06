"""
Is MATH's slowness (long NFE) a per-step CONFIDENCE problem or an intrinsic TASK-LENGTH problem?

Read-only analysis over generation JSONs we already have (no new eval runs). Per rollout:
    tokens_per_pass = effective_length / nfe
under fast-dLLM this is a direct confidence proxy -- a confident model commits many tokens per
forward pass, so a high tokens_per_pass at a given length means the model wasn't hesitating even
though the rollout ran long.

Bucket by completion length (0-128/128-256/256-384/384-512/512+), and for CORRECT rollouts only,
report tokens_per_pass per bucket:
  - tok/pass STAYS HIGH for long-correct rollouts -> long because the problem is long, but the
    model is confident -> there's left-shift headroom (a sharper teacher / higher
    sd_train_threshold could compress NFE there without hurting accuracy).
  - tok/pass DROPS for long-correct rollouts -> the model is genuinely dawdling/low-confidence on
    the hard tail -> no free left-shift; a length penalty just makes it quit early, which is
    consistent with why target=300/400 hurt.

Usage: python3 analyze_tokens_per_pass.py <eval_results_dir> [<eval_results_dir> ...]
Writes a table to stdout AND a CSV of the raw per-rollout rows (for audit) next to this script,
named tokens_per_pass_<dirname>.csv.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from parse_and_get_acc import parse_math_answers

BUCKETS = [(0, 128), (128, 256), (256, 384), (384, 512), (512, 10**9)]


def load_rows(dirpath):
    """One row per rollout: effective_tokens (tiktoken proxy, same 'eff-len' used everywhere
    else in this repo), is_correct, nfe (forward passes actually taken), and their ratio."""
    rows = []
    for f in sorted(glob.glob(f"{dirpath}/*_generations.json")):
        raw = json.load(open(f))["generations"]
        _, _, items, _ = parse_math_answers(json_path=f)
        assert len(raw) == len(items), f"{f}: raw/parsed length mismatch"
        for r, it in zip(raw, items):
            nfe = r.get("nfe")
            if not nfe:
                continue
            rows.append(
                {
                    "file": os.path.basename(f),
                    "question": it["question"][:80],
                    "len": it["effective_tokens"],
                    "correct": it["is_correct"],
                    "nfe": nfe,
                    "tok_per_pass": it["effective_tokens"] / nfe,
                }
            )
    return rows


def bucket_table(rows):
    lines = []
    header = f"{'bucket':>10} {'n_all':>6} {'n_correct':>9} {'acc%':>6} | {'tok/pass ALL':>13} | {'tok/pass CORRECT':>17} | {'tok/pass WRONG':>15}"
    lines.append(header)
    for lo, hi in BUCKETS:
        sub = [r for r in rows if lo <= r["len"] < hi]
        if not sub:
            continue
        correct = [r for r in sub if r["correct"]]
        wrong = [r for r in sub if not r["correct"]]
        acc = len(correct) / len(sub) * 100
        tpp_all = np.mean([r["tok_per_pass"] for r in sub])
        tpp_c = np.mean([r["tok_per_pass"] for r in correct]) if correct else float("nan")
        tpp_w = np.mean([r["tok_per_pass"] for r in wrong]) if wrong else float("nan")
        lbl = f"{lo}-{hi if hi < 10**9 else '+'}"
        lines.append(
            f"{lbl:>10} {len(sub):>6} {len(correct):>9} {acc:>5.1f}% | "
            f"{tpp_all:>13.3f} | {tpp_c:>17.3f} | {tpp_w:>15.3f}"
        )
    return "\n".join(lines)


def main():
    dirs = sys.argv[1:]
    if not dirs:
        print(__doc__)
        sys.exit(1)
    for d in dirs:
        label = d.rstrip("/").replace("/", "_")
        rows = load_rows(d)
        if not rows:
            print(f"\n=== {d}: no generations found ===")
            continue
        print(f"\n=== {d}  (n={len(rows)}) ===")
        print(bucket_table(rows))

        csv_path = os.path.join(os.path.dirname(__file__), f"tokens_per_pass_{label}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["file", "question", "len", "correct", "nfe", "tok_per_pass"])
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"[raw per-rollout rows written to {csv_path}]")


if __name__ == "__main__":
    main()
