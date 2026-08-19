"""
Matplotlib recreation of eval/plots/lcb_pareto_ck2000.html (the Claude-artifact chart):
base LLaDA-8B-Instruct vs. self-distilled checkpoint-2000 on LiveCodeBench, pass@1 accuracy
vs. mean NFE across the fast_dllm threshold sweep (0.5-0.99).

Colors/spacing follow the same reference palette used for the HTML version (categorical
slots 1/2 -- blue/orange -- from the dataviz skill's palette.md), so the two renders match.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

# ---- data (mean NFE, pass@1 %) per fast_dllm threshold ----
BASE = [
    ("0.5", 63.7, 5.33), ("0.6", 76.4, 10.00), ("0.7", 89.6, 12.00), ("0.8", 106.2, 15.33),
    ("0.9", 127.1, 13.33), ("0.95", 144.4, 13.33), ("0.99", 174.3, 12.67),
]
CK2000 = [
    ("0.5", 28.8, 1.33), ("0.6", 32.6, 3.33), ("0.7", 37.1, 6.67), ("0.8", 44.2, 6.67),
    ("0.9", 55.6, 14.00), ("0.95", 67.9, 14.00), ("0.99", 93.8, 16.00),
]

# ---- palette (light mode; see dataviz skill references/palette.md) ----
SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#2a78d6"  # base model
SERIES_2 = "#eb6834"  # self-distilled ck2000

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

fig, ax = plt.subplots(figsize=(8.6, 4.5), dpi=200)
fig.patch.set_facecolor(PAGE)
ax.set_facecolor(SURFACE)

for spine in ax.spines.values():
    spine.set_visible(False)
ax.spines["left"].set_visible(True)
ax.spines["bottom"].set_visible(True)
ax.spines["left"].set_color(AXIS)
ax.spines["bottom"].set_color(AXIS)
ax.spines["left"].set_linewidth(1)
ax.spines["bottom"].set_linewidth(1)

ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
ax.set_axisbelow(True)


def draw_series(data, color, label):
    xs = [d[1] for d in data]
    ys = [d[2] for d in data]
    ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    ax.plot(
        xs, ys, "o", markersize=8, markerfacecolor=color, markeredgecolor=SURFACE,
        markeredgewidth=2, zorder=4,
    )
    ax.annotate(
        label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
        va="center", fontsize=11, fontweight="bold", color=color,
    )


draw_series(BASE, SERIES_1, "Base")
draw_series(CK2000, SERIES_2, "SD ck2000")

ax.set_xlim(0, 190)
ax.set_ylim(0, 18)
ax.xaxis.set_major_locator(MultipleLocator(20))
ax.yaxis.set_major_locator(MultipleLocator(3))
ax.tick_params(colors=TEXT_MUTED, labelsize=10, length=0)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_color(TEXT_MUTED)
ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")

ax.set_xlabel("mean NFE (denoising steps per generation)", fontsize=11, color=TEXT_SECONDARY, labelpad=10)
ax.set_ylabel("pass@1 accuracy", fontsize=11, color=TEXT_SECONDARY, labelpad=10)

fig.suptitle(
    "LiveCodeBench: accuracy vs. denoising steps",
    x=0.085, y=0.98, ha="left", fontsize=13.5, fontweight="bold", color=TEXT_PRIMARY,
)
fig.text(
    0.075, 0.905,
    "150-problem release_v5 subset · gen_length=256 · fast_dllm threshold sweep (0.5–0.99), each point one threshold",
    ha="left", fontsize=9, color=TEXT_SECONDARY,
)

# Explicit proxy handles, one per series -- do NOT rely on ax.legend([str1, str2]) with
# no handles: it silently grabs the first N unlabeled artists in z-order (here, the base
# series' own line + marker), mismatching color to label. Line2D proxies bound to the
# same colors are the reliable way to guarantee legend swatch == series color.
legend_handles = [
    Line2D([0], [0], color=SERIES_1, linewidth=2, marker="o", markersize=6,
           markerfacecolor=SERIES_1, markeredgecolor=SURFACE, markeredgewidth=1.5,
           label="Base model (LLaDA-8B-Instruct)"),
    Line2D([0], [0], color=SERIES_2, linewidth=2, marker="o", markersize=6,
           markerfacecolor=SERIES_2, markeredgecolor=SURFACE, markeredgewidth=1.5,
           label="Self-distilled (checkpoint-2000)"),
]
legend = ax.legend(
    handles=legend_handles,
    loc="upper left", bbox_to_anchor=(0.0, 1.16), frameon=False, fontsize=9.5,
    labelcolor=TEXT_SECONDARY, handlelength=1.8, ncol=1,
)

fig.text(
    0.085, 0.01,
    "NFE = mean number of forward passes (denoising steps) per generation. Self-distillation shifts the curve\n"
    "up and left: at matched or higher accuracy, checkpoint-2000 needs roughly half the NFE of the base model\n"
    "in the thr=0.9–0.99 range.",
    ha="left", va="bottom", fontsize=8.5, color=TEXT_MUTED,
)

fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.24)

fig.savefig("plots/lcb_pareto_ck2000.png", facecolor=fig.get_facecolor())
fig.savefig("plots/lcb_pareto_ck2000.pdf", facecolor=fig.get_facecolor())
print("wrote plots/lcb_pareto_ck2000.png and .pdf")
