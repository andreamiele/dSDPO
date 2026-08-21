"""Ground-truth (official) reference-solution length distribution, by the LLaDA tokenizer.

For each task: how long is the OFFICIAL reference solution (not a model rollout), tokenized with
the LLaDA tokenizer. One histogram per benchmark, all on the same footing.

Usage:
    python analyze_ground_truth_length.py [task ...]   # default: all four
"""
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer

from plotting_style import *  # noqa: F401,F403 -- text_width, fs_m1, etc.

matplotlib.rc("text", usetex=False)  # same reason as every other plotting notebook in this repo:
                                       # real LaTeX treats an unescaped "%" as a comment character
                                       # and silently truncates labels like "(%)".

TOKENIZER = AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)


def tok_len(text):
    return len(TOKENIZER(text, add_special_tokens=False)["input_ids"])


def plot_length_distribution(task_title, all_lens, savepath, length_target=None):
    n_total = len(all_lens)
    fig, ax = plt.subplots(figsize=(text_width * 0.85, text_width * 0.62))
    ax.hist(all_lens, bins=30, color="tab:blue", edgecolor="white")
    ax.set_xlabel("ground-truth solution length (tokens)")
    ax.set_ylabel("count")
    ax.set_title(f"{task_title}: ground-truth (official) solution length, by LLaDA tokenizer\n"
                 f"n={n_total} problems")

    ymax = ax.get_ylim()[1]
    label_bbox = dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75)
    if length_target is not None:
        ax.axvline(length_target, color="tab:purple", linestyle="-.", linewidth=1.4)
        ax.text(length_target, ymax * 0.95, f"sd_length_target={length_target}", rotation=90,
                va="top", ha="right", fontsize=fs_m1, color="tab:purple", bbox=label_bbox)
    for p, style in [(90, "dotted"), (95, "dashed"), (99, (0, (1, 1)))]:
        val = np.percentile(all_lens, p)
        ax.axvline(val, color="dimgray", linestyle=style, linewidth=0.9)
        ax.text(val, ymax * 0.95, f"p{p}={val:.0f}", rotation=90, va="top", ha="right",
                fontsize=fs_m1, color="dimgray", bbox=label_bbox)

    if length_target is not None:
        pct = 100.0 * sum(1 for x in all_lens if x > length_target) / n_total
        print(f"  {pct:.1f}% of official solutions exceed sd_length_target={length_target}")

    fig.savefig(f"{savepath}.pdf", bbox_inches="tight")
    fig.savefig(f"{savepath}.png", dpi=150, bbox_inches="tight")
    plt.show()

    print(f"  n={n_total}, mean={np.mean(all_lens):.1f}, median={np.median(all_lens):.0f}, "
          f"p90={np.percentile(all_lens, 90):.0f}, p95={np.percentile(all_lens, 95):.0f}, "
          f"p99={np.percentile(all_lens, 99):.0f}, max={max(all_lens)}")
    return all_lens


# --------------------------------------------------------------------------------------------
# MATH-500 -- test split (500 problems), the same split used for the MATH length-graded SD runs'
# target decisions.
def analyze_math500():
    data = load_dataset("HuggingFaceH4/MATH-500", split="test")
    lens = [tok_len(row["solution"]) for row in data]
    plot_length_distribution("MATH-500", lens, savepath="plots/math500_groundtruth_length")


# --------------------------------------------------------------------------------------------
# GSM8K -- test split (1319 problems), same as evaluated in plots_fastdllm_gsm8k.ipynb. `answer`
# is the full official reasoning chain + final answer (before extract_hash_answer strips it down
# to just the number).
def analyze_gsm8k():
    data = load_dataset("openai/gsm8k", "main", split="test")
    lens = [tok_len(row["answer"]) for row in data]
    plot_length_distribution("GSM8K", lens, savepath="plots/gsm8k_groundtruth_length",
                              length_target=160)


# --------------------------------------------------------------------------------------------
# MBPP -- sanitized test split (257 problems), same as evaluated in plots_fastdllm_mbpp.ipynb.
# `code` is the complete reference function (signature + body).
def analyze_mbpp():
    data = load_dataset("mbpp", "sanitized", split="test")
    lens = [tok_len(row["code"]) for row in data]
    plot_length_distribution("MBPP", lens, savepath="plots/mbpp_groundtruth_length",
                              length_target=160)


# --------------------------------------------------------------------------------------------
# HumanEval -- test split (164 problems), same as evaluated in plots_fastdllm_humaneval.ipynb.
# `canonical_solution` is only the completion body -- concatenate with `prompt` (the signature)
# to approximate the full function.
def analyze_humaneval():
    data = load_dataset("openai/openai_humaneval", split="test")
    lens = [tok_len(row["prompt"] + row["canonical_solution"]) for row in data]
    plot_length_distribution("HumanEval", lens, savepath="plots/humaneval_groundtruth_length",
                              length_target=160)


# --------------------------------------------------------------------------------------------
# Training-set counterparts -- same fields/splits as diffu-grpo/data_utils.py's loaders, so
# these are the ACTUAL rollout targets the length-graded SD runs trained against (as opposed to
# the eval benchmarks above, which are held-out and only used to decide/sanity-check targets).

# MATH training set (Hendrycks, 7 subject configs concatenated, ~7.5K problems) -- disjoint from
# MATH-500 (see diffu-grpo/data_utils.py:get_math_questions).
def analyze_math_train():
    _MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                     "number_theory", "prealgebra", "precalculus"]
    data = concatenate_datasets(
        [load_dataset("EleutherAI/hendrycks_math", c, split="train") for c in _MATH_CONFIGS]
    )
    lens = [tok_len(row["solution"]) for row in data]
    plot_length_distribution("MATH (Hendrycks train)", lens, savepath="plots/math_train_groundtruth_length")


# GSM8K training set (7473 problems) -- see diffu-grpo/data_utils.py:get_gsm8k_questions.
def analyze_gsm8k_train():
    data = load_dataset("openai/gsm8k", "main", split="train")
    lens = [tok_len(row["answer"]) for row in data]
    plot_length_distribution("GSM8K (train)", lens, savepath="plots/gsm8k_train_groundtruth_length",
                              length_target=160)


# Code training set (KodCode-Light-RL-10K) -- the actual "code" dataset behind the MBPP/HumanEval
# SD checkpoints. get_code_questions() reserves 10% for a different experiment via a fixed-seed
# train_test_split and trains on the remaining 90% -- mirrored exactly here so this is the actual
# training distribution, not the full raw dataset.
def analyze_code_train():
    data = load_dataset("KodCode/KodCode-Light-RL-10K", split="train")
    data = data.train_test_split(test_size=0.1, seed=42)["train"]
    lens = [tok_len(row["solution"]) for row in data]
    plot_length_distribution("Code (KodCode train)", lens, savepath="plots/code_train_groundtruth_length",
                              length_target=160)


TASKS = {
    "math500": analyze_math500,
    "gsm8k": analyze_gsm8k,
    "mbpp": analyze_mbpp,
    "humaneval": analyze_humaneval,
    "math_train": analyze_math_train,
    "gsm8k_train": analyze_gsm8k_train,
    "code_train": analyze_code_train,
}

if __name__ == "__main__":
    requested = sys.argv[1:] or list(TASKS)
    for name in requested:
        print(f"==== {name} ====")
        TASKS[name]()
