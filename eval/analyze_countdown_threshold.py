"""Why do Countdown TSD thresholds differ in accuracy at near-equal NFE? Uses the --save_trace re-run.

Tables: (1) acc/NFE/length/error types, (2) confidence & commit structure, equation span vs rest,
(3) problems lost vs thr0.99: same reasoning plan / repeated number, (4) accuracy by how parallel the
equation was committed (confounded by difficulty), (5) NFE split answer / after first EOS.
Ratios are sum/sum over samples.

Usage: python analyze_countdown_threshold.py [--canvas 256 128]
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
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parse_and_get_acc import parse_countdown_answers  # noqa: E402

RUN = "sd_countdown_gdsd_fastdllm_20260821_131637_ck2000_L{L}"
TRACE = os.path.join(HERE, "eval_results/fastdllm_countdown_trace", RUN)
SAVED = os.path.join(HERE, "eval_results/fastdllm_countdown", RUN)
OUT = os.path.join(HERE, "countdown_threshold")
BLOCK = 32
EOS_IDS = {126081, 126348}
HI = 0.99
GARBLED = re.compile(r"\d\s+\d|[+\-*/]\s*[+*/]|^\s*[+*/]|[+\-*/]\s*$|\(\s*\)")

_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)
    return _tok


def gens_of(d):
    out = []
    for fp in sorted(glob.glob(os.path.join(d, "*_generations.json"))):
        g = json.load(open(fp))["generations"]
        with contextlib.redirect_stdout(io.StringIO()):
            items = parse_countdown_answers(json_data={"generations": g})[2]
        for i, (x, it) in enumerate(zip(g, items)):
            x.update(key=(fp.rsplit("_", 2)[-2], i),  # (rank, idx): filenames embed the threshold
                      correct=bool(it["is_correct"]), eq=it["extracted_answer"])
            out.append(x)
    return out


def boxed_char_span(text):
    """(start, end) chars of the last \\boxed{...} content, or None."""
    s = text.rfind("\\boxed{")
    if s < 0:
        return None
    i, depth = s + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return i, j
    return None


def error_type(x):
    if x["correct"]:
        return "correct"
    if "\\boxed{" not in x["generations"]:
        return "format"
    nums = sorted(int(n) for n in re.findall(r"\d+", x["eq"]))
    return "value" if nums == sorted(x["ground_truth"][0]) else "numbers"


def annotate(x):
    """Per-sample token-level fields from the trace."""
    ids = x["token_ids"]
    L = len(ids)
    first_eos = next((i for i, t in enumerate(ids) if t in EOS_IDS), L)
    pieces = [tokenizer().decode([t]) for t in ids]
    starts = np.cumsum([0] + [len(p) for p in pieces[:-1]])
    text = "".join(pieces[:first_eos])
    span = boxed_char_span(text)
    eq_mask = np.zeros(L, bool)
    if span:
        ends = starts + np.array([len(p) for p in pieces])
        eq_mask[:first_eos] = ((ends > span[0]) & (starts < span[1]))[:first_eos]
    step = np.array(x["commit_step"])
    blk = np.arange(L) // BLOCK
    block_first = {b: step[blk == b].min() for b in set(blk)}
    x.update(
        eff_len=first_eos, content=np.arange(L) < first_eos, eq_mask=eq_mask, step=step,
        cconf=np.array(x["commit_conf"]), fconf=np.array(x["first_conf"]),
        at_first=np.array([step[i] == block_first[blk[i]] for i in range(L)]),
        err=error_type(x), garbled=bool(span) and bool(GARBLED.search(text[span[0]:span[1]])),
        ans_start=(int(np.argmax(eq_mask)) if eq_mask.any() else first_eos),
    )
    eq_steps = set(step[eq_mask].tolist())
    x.update(eq_tok=int(eq_mask.sum()), eq_steps=len(eq_steps))
    return x


def verify(L, thr, rows):
    saved = {g["key"]: g for g in gens_of(os.path.join(SAVED.format(L=L), f"thr{thr}"))}
    if not saved:
        return "no saved run"
    same_txt = np.mean([saved[r["key"]]["generations"] == r["generations"] for r in rows if r["key"] in saved])
    same_nfe = np.mean([saved[r["key"]]["nfe"] == r["nfe"] for r in rows if r["key"] in saved])
    acc_s = 100 * np.mean([g["correct"] for g in saved.values()])
    return f"text match {100*same_txt:.1f}%, nfe match {100*same_nfe:.1f}%, saved acc {acc_s:.1f}"


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def show(title, rows, fmt="{:>9.2f}"):
    print(f"\n=== {title} ===")
    keys = list(rows[0])
    print(" ".join(f"{k[:9]:>9}" for k in keys))
    for r in rows:
        print(" ".join(fmt.format(v) if isinstance(v, float) else f"{v!s:>9}" for v in r.values()))


def reasoning_plan(text):
    """Numbers mentioned in the reasoning, in order."""
    r = re.split(r"</reasoning>|<answer>|</answering", text)[0]
    return [int(n) for n in re.findall(r"\d+", r)]


def repeated_number(x):
    used = Counter(int(n) for n in re.findall(r"\d+", x["eq"]))
    have = Counter(x["ground_truth"][0])
    return any(used[n] > have[n] for n in used if n in have)


def nfe_split(x):
    """Forward passes committing only answer tokens / both / only tokens after the first EOS."""
    fe, st = x["eff_len"], x["step"]
    a = m = o = 0
    for s in set(st.tolist()):
        ans, aft = (st[:fe] == s).any(), (st[fe:] == s).any()
        m += ans and aft
        a += ans and not aft
        o += aft and not ans
    return a, m, o


def after_blocks(x):
    """(passes, has_stray_token) for each block entirely after the block where the answer ends."""
    ids, pb = x["token_ids"], x["nfe_per_block"]
    cb = -(-x["eff_len"] // BLOCK)
    return [(pb[b], any(t not in EOS_IDS for t in ids[b * BLOCK:(b + 1) * BLOCK])) for b in range(cb, len(pb))]


def run(L):
    dirs = sorted(glob.glob(os.path.join(TRACE.format(L=L), "thr*")), key=lambda d: float(d.split("thr")[-1]))
    data = {}
    for d in dirs:
        thr = float(d.split("thr")[-1])
        rows = gens_of(d)
        if not rows or "token_ids" not in rows[0]:
            continue
        data[thr] = [annotate(x) for x in rows]
        print(f"[L={L} thr={thr}] n={len(rows)} | {verify(L, d.split('thr')[-1], rows)}")
    if not data:
        return

    t1, t2, t3, t4, t5 = [], [], [], [], []
    ref = {x["key"]: x for x in data.get(HI, [])}
    for thr, rows in data.items():
        n = len(rows)
        cnt = lambda e: 100 * sum(x["err"] == e for x in rows) / n  # noqa: E731
        t1.append(dict(L=L, thr=thr, n=n, acc=cnt("correct"), nfe=float(np.mean([x["nfe"] for x in rows])),
                       eff_len=float(np.mean([x["eff_len"] for x in rows])),
                       blocks=float(np.mean([-(-x["eff_len"] // BLOCK) for x in rows])),
                       err_num=cnt("numbers"), err_val=cnt("value"), err_fmt=cnt("format"),
                       garbled=100 * float(np.mean([x["garbled"] for x in rows]))))

        cat = lambda f, m: np.concatenate([x[f][x[m]] if m else x[f] for x in rows])  # noqa: E731
        rest = [x["content"] & ~x["eq_mask"] for x in rows]
        for x, r in zip(rows, rest):
            x["rest"] = r
        eq_rows = [x for x in rows if x["eq_tok"] > 0]
        nfe_eq = sum(x["eq_steps"] for x in eq_rows)
        t2.append(dict(
            L=L, thr=thr,
            all_first_hi=100 * float(np.mean(cat("fconf", None) > HI)),  # all positions incl. EOS
            cont_first_hi=100 * float(np.mean(cat("fconf", "content") > HI)),
            rest_first_hi=100 * float(np.mean(cat("fconf", "rest") > HI)),
            eq_first_hi=100 * float(np.mean(cat("fconf", "eq_mask") > HI)),
            rest_conf=float(np.mean(cat("cconf", "rest"))), eq_conf=float(np.mean(cat("cconf", "eq_mask"))),
            rest_at_1st=100 * float(np.mean(cat("at_first", "rest"))),
            eq_at_1st=100 * float(np.mean(cat("at_first", "eq_mask"))),
            eq_tok=float(np.mean([x["eq_tok"] for x in eq_rows])),
            eq_steps=float(np.mean([x["eq_steps"] for x in eq_rows])),
            eq_tpf=sum(x["eq_tok"] for x in eq_rows) / nfe_eq,
            eq_1step=100 * float(np.mean([x["eq_steps"] == 1 for x in eq_rows])),
            nfe_eq_share=100 * nfe_eq / sum(x["nfe"] for x in eq_rows),
        ))

        if thr != HI and ref:
            lost = [x for x in rows if ref[x["key"]]["correct"] and not x["correct"]]
            same = [x for x in lost if reasoning_plan(x["generations"]) == reasoning_plan(ref[x["key"]]["generations"])]
            t3.append(dict(L=L, thr=thr, lost=len(lost), same_plan=len(same),
                           same_plan_pct=100 * len(same) / max(len(lost), 1),
                           same_plan_rep_num=sum(map(repeated_number, same)),
                           lost_rep_num_pct=100 * sum(map(repeated_number, lost)) / max(len(lost), 1)))

        split = np.array([nfe_split(x) for x in rows])
        blks = [b for x in rows for b in after_blocks(x)]
        clean, stray = [p for p, j in blks if not j], [p for p, j in blks if j]
        late = ["\\boxed" in tokenizer().decode(x["token_ids"][x["eff_len"]:]) for x in rows]
        t5.append(dict(
            L=L, thr=thr, nfe=float(np.mean([x["nfe"] for x in rows])),
            ans_only=float(split[:, 0].mean()), both=float(split[:, 1].mean()), after_only=float(split[:, 2].mean()),
            tail_nonEOS=100 * float(np.mean([any(t not in EOS_IDS for t in x["token_ids"][x["eff_len"]:]) for x in rows])),
            boxed_after_EOS=100 * float(np.mean(late)),
            stray_blk=100 * len(stray) / max(len(blks), 1),
            pass_clean=float(np.mean(clean)) if clean else float("nan"),
            pass_stray=float(np.mean(stray)) if stray else float("nan"),
            rep_num=100 * float(np.mean([repeated_number(x) for x in rows])),
        ))

    pool = [x for rows in data.values() for x in rows if x["eq_tok"] > 0]
    for lo, hi, lab in [(-1, 1.0, "<=1"), (1.0, 2.0, "(1,2]"), (2.0, 4.0, "(2,4]"), (4.0, 1e9, ">4")]:
        sub = [x for x in pool if lo < x["eq_tok"] / x["eq_steps"] <= hi]
        if sub:
            t4.append(dict(L=L, eq_tok_per_step=lab, n=len(sub), acc=100 * float(np.mean([x["correct"] for x in sub])),
                           garbled=100 * float(np.mean([x["garbled"] for x in sub]))))

    show(f"L={L} (1) accuracy, NFE, length, error types (% of samples)", t1)
    show(f"L={L} (2) confidence/commit: % first-pass conf>{HI}, mean commit conf, % committed on block's 1st pass; "
         "equation tokens/steps (eq_tpf = sum tok / sum steps), nfe_eq_share = % of NFE that commit an equation token", t2)
    if t3:
        show(f"L={L} (3) lost = correct@{HI} but wrong here; same_plan = reasoning mentions the same numbers in the same "
             f"order as at {HI} (lower bound); rep_num = expression repeats a given number", t3)
    show(f"L={L} (4) accuracy by equation tokens per step, pooled over thresholds", t4)
    show(f"L={L} (5) per-problem NFE: passes committing only answer / both / only after-first-EOS tokens; "
         "% problems with non-EOS tokens or \\boxed after first EOS; after-answer blocks: % with stray tokens, "
         "mean passes per clean / stray block; % expressions repeating a number", t5)
    for name, t in [("acc_errors", t1), ("commit", t2), ("lost_vs_hi", t3), ("eq_parallel_acc", t4), ("nfe_split", t5)]:
        if t:
            write(f"{name}_L{L}.csv", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canvas", type=int, nargs="+", default=[256, 128])
    for L in ap.parse_args().canvas:
        run(L)


if __name__ == "__main__":
    main()
