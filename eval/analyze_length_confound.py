"""Is TSD's NFE reduction just shorter outputs? Per-block NFE, length distributions, length-matched NFE/acc.

Read-only over existing *_generations.json. Re-tokenizes text with the LLaDA tokenizer to recover EOS
positions; per-block NFE is bounded as (nfe - n_eos_blocks) since every block costs >= 1 pass.

Usage: python analyze_length_confound.py [--tasks math mbpp gsm8k] [--canvas 256] [--thr 0.9]
"""
import argparse
import contextlib
import csv
import glob
import io
import json
import os
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parse_and_get_acc import parse_gsm_answers, parse_math_answers  # noqa: E402

ER = os.path.join(HERE, "eval_results")
OUT = os.path.join(HERE, "length_confound")
PLOTS = os.path.join(HERE, "plots")
BLOCK = 32
EOS_IDS = {126081, 126348}  # <|endoftext|>, <|eot_id|>

# task -> model -> dir template ({L} = eval canvas); same runs as ablate_rawreward_vs_lengraded.ipynb
RUNS = {
    "math": {
        "base": "fastdllm_math/base_L{L}",
        "raw": "fastdllm_math/sd_math_fastdllm_L256_onpolicy_20276816_ck500_L{L}",
        "lengraded": "fastdllm_math/sd_math_fastdllm_L256_onpolicy_lengrade_target180_20448526_ck500_L{L}",
    },
    "mbpp": {
        "base": "fastdllm_code/mbpp_baseline_L{L}",
        "raw": "fastdllm_code/mbpp_sd_code_fastdllm_L256_naive_18139361_ck2000_L{L}",
        "lengraded": "fastdllm_code/mbpp_sd_code_fastdllm_L256_lengrade_target160_19562328_ck2000_L{L}",
    },
    "gsm8k": {
        "base": "fastdllm/baseline",  # L=256 only locally; TSD gens live on the H200 cluster
    },
    # paper run (cross_task_ckpt_compare.ipynb): raw-reward, no length penalty, trained at L=128
    "countdown": {
        "base": {128: "fastdllm_countdown/gdsd_countdown_baseline",
                 256: "fastdllm_countdown/gdsd_countdown_baseline_L256",
                 512: "fastdllm_countdown/gdsd_countdown_baseline_L512"},
        "raw": "fastdllm_countdown/sd_countdown_gdsd_fastdllm_20260821_131637_ck2000_L{L}",
    },
}
BASE_LABEL = {"countdown": "GDSD (Fast-dLLM)"}
STYLE = {
    "base": dict(color="#eb6834", marker="o", label="LLaDA (Fast-dLLM)"),
    "raw": dict(color="#2a78d6", marker="^", label="TSD (raw-reward)"),
    "lengraded": dict(color="#1baf7a", marker="s", label="TSD (length-aware)"),
}
TITLE = {"math": "MATH-500", "mbpp": "MBPP", "gsm8k": "GSM8K", "countdown": "Countdown"}
FIELDS = ["task", "model", "thr", "file", "idx", "correct", "aligned", "nfe", "eff_len", "retok_len",
          "n_blocks", "n_eos_blocks", "n_content_blocks", "nfe_content_ub"]

_tok = None


def label_of(task, model):
    return BASE_LABEL.get(task, STYLE[model]["label"]) if model == "base" else STYLE[model]["label"]


def tokenizer():
    global _tok
    if _tok is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)
    return _tok


def correctness(task, path):
    with contextlib.redirect_stdout(io.StringIO()):
        if task == "math":
            items = parse_math_answers(json_path=path)[2]
        elif task == "gsm8k":
            items = parse_gsm_answers(json_path=path)[2]
        elif task == "mbpp":
            from parser_json import parse_mbpp_answers
            items = parse_mbpp_answers(json_path=path)[2]
        elif task == "countdown":
            from parse_and_get_acc import parse_countdown_answers
            items = parse_countdown_answers(json_path=path)[2]
    return [bool(it["is_correct"]) for it in items]


def task_files(task, d):
    pat = "*mbpp*_generations.json" if task == "mbpp" else "*_generations.json"
    return sorted(glob.glob(os.path.join(d, pat)))


def sample_row(text, nfe, gen_len):
    ids = tokenizer()(text, add_special_tokens=False)["input_ids"]
    first = next((i for i, t in enumerate(ids) if t in EOS_IDS), None)
    n_blocks = gen_len // BLOCK
    if len(ids) == gen_len:  # exact round-trip
        eff, aligned = (first if first is not None else gen_len), True
        n_eos = sum(all(t in EOS_IDS for t in ids[b * BLOCK:(b + 1) * BLOCK]) for b in range(n_blocks))
    else:
        # content merged on re-tokenization; a pure-EOS tail (special tokens) is still exact, so count from the end
        tail_ok = first is not None and all(t in EOS_IDS for t in ids[first:])
        eff = gen_len - (len(ids) - first) if tail_ok else (gen_len if first is None else first)
        aligned = tail_ok or first is None
        n_eos = n_blocks - -(-eff // BLOCK)
    return dict(eff_len=eff, retok_len=len(ids), aligned=aligned, n_blocks=n_blocks, n_eos_blocks=n_eos,
                n_content_blocks=n_blocks - n_eos, nfe_content_ub=nfe - n_eos)


def load_task(task, canvas, refresh=False):
    """Per-sample rows for all models/thresholds of a task, cached as CSV."""
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, f"rows_{task}_L{canvas}.csv")
    if os.path.exists(cache) and not refresh:
        with open(cache) as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k in FIELDS[5:]:
                r[k] = r[k] == "True" if k in ("correct", "aligned") else int(r[k])
            r["thr"] = float(r["thr"])
        return rows
    rows = []
    for model, tmpl in RUNS[task].items():
        sub = tmpl.get(canvas) if isinstance(tmpl, dict) else tmpl.format(L=canvas)
        if sub is None:
            continue
        root = os.path.join(ER, sub)
        for d in sorted(glob.glob(os.path.join(root, "thr*"))):
            thr = float(re.search(r"thr([0-9.]+)$", d).group(1))
            for fp in task_files(task, d):
                data = json.load(open(fp))
                gen_len = data.get("gen_length", canvas)
                if gen_len != canvas:
                    continue
                corr = correctness(task, fp)
                gens = data["generations"]
                assert len(corr) == len(gens), fp
                for i, (g, c) in enumerate(zip(gens, corr)):
                    if g.get("nfe") is None:
                        continue
                    rows.append(dict(task=task, model=model, thr=thr, file=os.path.basename(fp), idx=i,
                                     correct=c, nfe=int(g["nfe"]), **sample_row(g["generations"], int(g["nfe"]), gen_len)))
            print(f"[{task}] {model} thr={thr}: {sum(1 for r in rows if r['model']==model and r['thr']==thr)} samples")
    with open(cache, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def clean(rows, canvas):
    """Drop samples whose EOS position can't be recovered exactly (non-EOS tokens after a length mismatch)."""
    ok = [r for r in rows if r["aligned"]]
    return ok, len(rows) - len(ok)


def summarize(rows):
    nfe = np.array([r["nfe"] for r in rows], float)
    eff = np.array([r["eff_len"] for r in rows], float)
    ncb = np.array([r["n_content_blocks"] for r in rows], float)
    nfec = np.array([r["nfe_content_ub"] for r in rows], float)
    has = ncb > 0
    return dict(
        n=len(rows), acc=100 * np.mean([r["correct"] for r in rows]), nfe=nfe.mean(), eff_len=eff.mean(),
        # ratios of means (sum/sum), so TPF == mean eff_len / mean NFE
        tpf=eff.sum() / nfe.sum(), content_blocks=ncb.mean(), eos_blocks=(len(rows) and np.mean([r["n_eos_blocks"] for r in rows])),
        nfe_per_content_block=nfec[has].sum() / ncb[has].sum(),
        content_tpf=eff[has].sum() / nfec[has].sum(),
    )


def table_a(task, rows, canvas):
    cols = ["n", "acc", "nfe", "eff_len", "tpf", "content_blocks", "eos_blocks", "nfe_per_content_block", "content_tpf"]
    out = []
    print(f"\n=== {TITLE[task]} L={canvas}: Table A (per model x threshold) ===")
    print(f"{'model':>10} {'thr':>5} " + " ".join(f"{c:>10.10}" for c in cols))
    for model in RUNS[task]:
        for thr in sorted({r["thr"] for r in rows if r["model"] == model}):
            sub = [r for r in rows if r["model"] == model and r["thr"] == thr]
            s = summarize(sub)
            out.append(dict(task=task, model=model, thr=thr, **s))
            print(f"{model:>10} {thr:>5} " + " ".join(f"{s[c]:>10.2f}" for c in cols))
    path = os.path.join(OUT, f"table_{task}_L{canvas}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "model", "thr"] + cols)
        w.writeheader()
        w.writerows(out)
    return out


def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_ratio_ci(num, den, n=1000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    r = num[idx].sum(1) / den[idx].sum(1)
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def length_matched(task, rows, canvas, thr, min_n):
    edges = list(range(0, canvas + 1, BLOCK))
    res = {}
    print(f"\n=== {TITLE[task]} L={canvas} thr={thr}: length-matched (eff-len buckets, n>={min_n}) ===")
    print(f"{'bucket':>9} " + " ".join(f"{m:>28}" for m in RUNS[task]))
    for lo, hi in zip(edges[:-1], edges[1:]):
        hi_incl = hi if hi < canvas else canvas + 1  # last bucket includes truncated (eff_len == canvas)
        cells = []
        for model in RUNS[task]:
            sub = [r for r in rows if r["model"] == model and r["thr"] == thr and lo <= r["eff_len"] < hi_incl]
            if len(sub) >= min_n:
                nfe = [r["nfe"] for r in sub]
                num = [r["nfe_content_ub"] for r in sub if r["n_content_blocks"] > 0]
                den = [r["n_content_blocks"] for r in sub if r["n_content_blocks"] > 0]
                res[(model, lo)] = dict(n=len(sub), nfe=np.mean(nfe), nfe_ci=boot_ci(nfe), pcb=sum(num) / sum(den),
                                        pcb_ci=boot_ratio_ci(num, den), acc=100 * np.mean([r["correct"] for r in sub]))
                cells.append(f"n={len(sub):4d} nfe={np.mean(nfe):5.1f} acc={res[(model, lo)]['acc']:4.1f}")
            else:
                cells.append(f"n={len(sub):4d} {'-':>19}")
        print(f"{lo:>4}-{hi:<4} " + " ".join(f"{c:>28}" for c in cells))
    return res, edges


def plot_task(task, rows, canvas, thr, min_n):
    models = [m for m in RUNS[task] if any(r["model"] == m and r["thr"] == thr for r in rows)]
    if not models:
        print(f"[{task}] no rows at thr={thr}, skipping plots")
        return
    res, edges = length_matched(task, rows, canvas, thr, min_n)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    # (B) length distribution
    ax = axes[0]
    bins = np.arange(0, canvas + BLOCK // 4 + 1, BLOCK // 4)
    for m in models:
        eff = [r["eff_len"] for r in rows if r["model"] == m and r["thr"] == thr]
        ax.hist(eff, bins=bins, histtype="step", linewidth=1.8, density=True, color=STYLE[m]["color"],
                label=f"{label_of(task, m)} (mean {np.mean(eff):.0f})")
    for e in edges[1:-1]:
        ax.axvline(e, color="grey", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("output length (tokens before EOS)")
    ax.set_ylabel("density")
    ax.set_title(f"{TITLE[task]}: output length")
    ax.legend(fontsize=7)
    # (C) length-matched NFE, NFE per content block, accuracy
    centers = {lo: lo + BLOCK / 2 for lo in edges[:-1]}
    for ax, key, ylab in [(axes[1], "nfe", "NFE"), (axes[2], "pcb", "NFE per non-EOS block (ub)"),
                          (axes[3], "acc", "accuracy (%)")]:
        for m in models:
            pts = sorted((lo, v) for (mm, lo), v in res.items() if mm == m)
            if not pts:
                continue
            xs = [centers[lo] for lo, _ in pts]
            ys = [v[key] for _, v in pts]
            ax.plot(xs, ys, marker=STYLE[m]["marker"], color=STYLE[m]["color"], linewidth=1.8, label=label_of(task, m))
            if key != "acc":
                ax.fill_between(xs, [v[key + "_ci"][0] for _, v in pts], [v[key + "_ci"][1] for _, v in pts],
                                color=STYLE[m]["color"], alpha=0.15)
        ax.set_xlabel("output-length bucket (tokens)")
        ax.set_ylabel(ylab)
        ax.set_title(f"length-matched {ylab.split(' (')[0]}")
        ax.set_xticks(edges)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle(f"{TITLE[task]}, L={canvas}, threshold={thr}", y=1.02)
    fig.tight_layout()
    os.makedirs(PLOTS, exist_ok=True)
    base = os.path.join(PLOTS, f"length_confound_{task}_L{canvas}_thr{thr}")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved {base}.png/.pdf]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["math", "mbpp", "gsm8k"])
    ap.add_argument("--canvas", type=int, default=256)
    ap.add_argument("--thr", type=float, nargs="+", default=[0.9])
    ap.add_argument("--min-n", type=int, default=15)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    for task in a.tasks:
        rows = load_task(task, a.canvas, a.refresh)
        rows, dropped = clean(rows, a.canvas)
        print(f"\n[{task}] {len(rows)} samples kept, {dropped} dropped (EOS position not recoverable)")
        if not rows:
            continue
        table_a(task, rows, a.canvas)
        for thr in a.thr:
            plot_task(task, rows, a.canvas, thr, a.min_n)


if __name__ == "__main__":
    main()
