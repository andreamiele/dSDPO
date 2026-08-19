"""
Matplotlib recreation of eval/plots/lcb_pareto_crosscanvas.html: base LLaDA-8B-Instruct vs.
self-distilled checkpoint-2000 on LiveCodeBench, pass@1 accuracy vs. mean NFE, one panel per
canvas (L=128/256/512, side by side). Same palette/marks as plot_lcb_pareto.py.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

PANELS = [
    {
        "canvas": 128, "sub": "shorter than training",
        "base": [("0.5", 39.9, 1.33), ("0.6", 46.7, 3.33), ("0.7", 54.6, 3.33), ("0.8", 63.4, 2.67),
                 ("0.9", 73.9, 3.33), ("0.95", 82.5, 4.00), ("0.99", 97.4, 3.33)],
        "ck2000": [("0.5", 14.9, 2.67), ("0.6", 17.4, 1.33), ("0.7", 19.9, 3.33), ("0.8", 23.9, 5.33),
                   ("0.9", 30.7, 6.00), ("0.95", 36.9, 4.67), ("0.99", 52.1, 6.00)],
    },
    {
        "canvas": 256, "sub": "training canvas",
        "base": [("0.5", 63.7, 5.33), ("0.6", 76.4, 10.00), ("0.7", 89.6, 12.00), ("0.8", 106.2, 15.33),
                 ("0.9", 127.1, 13.33), ("0.95", 144.4, 13.33), ("0.99", 174.3, 12.67)],
        "ck2000": [("0.5", 28.8, 1.33), ("0.6", 32.6, 3.33), ("0.7", 37.1, 6.67), ("0.8", 44.2, 6.67),
                   ("0.9", 55.6, 14.00), ("0.95", 67.9, 14.00), ("0.99", 93.8, 16.00)],
    },
    {
        "canvas": 512, "sub": "longer than training",
        "base": [("0.5", 118.5, 5.33), ("0.6", 141.9, 10.00), ("0.7", 162.1, 12.67), ("0.8", 190.9, 14.67),
                 ("0.9", 225.5, 16.67), ("0.95", 258.6, 16.00), ("0.99", 311.4, 16.67)],
        "ck2000": [("0.5", 50.8, 2.67), ("0.6", 60.6, 1.33), ("0.7", 67.7, 3.33), ("0.8", 79.6, 8.67),
                   ("0.9", 102.1, 10.00), ("0.95", 122.4, 14.00), ("0.99", 167.1, 14.00)],
    },
]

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

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=200, sharey=True)
fig.patch.set_facecolor(PAGE)

for ax, panel in zip(axes, PANELS):
    ax.set_facecolor(SURFACE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["bottom"].set_visible(True)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)

    for data, color in [(panel["base"], SERIES_1), (panel["ck2000"], SERIES_2)]:
        xs = [d[1] for d in data]
        ys = [d[2] for d in data]
        ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.plot(xs, ys, "o", markersize=6, markerfacecolor=color, markeredgecolor=SURFACE,
                 markeredgewidth=1.5, zorder=4)

    ax.set_xlim(0, None)
    ax.set_ylim(0, 18)
    ax.yaxis.set_major_locator(MultipleLocator(3))
    ax.tick_params(colors=TEXT_MUTED, labelsize=9, length=0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(TEXT_MUTED)
    ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax.set_xlabel("mean NFE", fontsize=9.5, color=TEXT_SECONDARY, labelpad=6)
    ax.set_title(f"L={panel['canvas']}", fontsize=12, fontweight="bold", color=TEXT_PRIMARY, pad=14)
    ax.text(0.5, 1.02, panel["sub"], transform=ax.transAxes, ha="center", fontsize=8.5, color=TEXT_MUTED)

fig.suptitle(
    "LiveCodeBench: accuracy vs. denoising steps, by canvas",
    x=0.065, y=0.99, ha="left", fontsize=14, fontweight="bold", color=TEXT_PRIMARY,
)
fig.text(
    0.065, 0.935,
    "150-problem release_v5 subset · fast_dllm threshold sweep (0.5–0.99), each point one threshold · self-distilled model trained at L=256",
    ha="left", fontsize=9.5, color=TEXT_SECONDARY,
)

legend_handles = [
    Line2D([0], [0], color=SERIES_1, linewidth=2, marker="o", markersize=6,
           markerfacecolor=SERIES_1, markeredgecolor=SURFACE, markeredgewidth=1.5,
           label="Base model (LLaDA-8B-Instruct)"),
    Line2D([0], [0], color=SERIES_2, linewidth=2, marker="o", markersize=6,
           markerfacecolor=SERIES_2, markeredgecolor=SURFACE, markeredgewidth=1.5,
           label="Self-distilled (checkpoint-2000)"),
]
fig.legend(
    handles=legend_handles, loc="upper left", bbox_to_anchor=(0.065, 0.90),
    frameon=False, fontsize=9.5, labelcolor=TEXT_SECONDARY, handlelength=1.8, ncol=2,
)

fig.text(
    0.065, 0.01,
    "NFE = mean number of forward passes (denoising steps) per generation; x-axis scaled per panel, y-axis shared for direct comparison.\n"
    "Self-distillation wins on NFE at every canvas, and on peak accuracy at L=128/256 (its training canvas) — but at L=512, beyond\n"
    "training length, the base model's peak accuracy overtakes it (16.67% vs 14.00%), even though ck2000 still reaches its own peak\n"
    "far more cheaply.",
    ha="left", va="bottom", fontsize=8.5, color=TEXT_MUTED,
)

fig.subplots_adjust(left=0.055, right=0.98, top=0.78, bottom=0.24, wspace=0.12)

fig.savefig("plots/lcb_pareto_crosscanvas.png", facecolor=fig.get_facecolor())
fig.savefig("plots/lcb_pareto_crosscanvas.pdf", facecolor=fig.get_facecolor())
print("wrote plots/lcb_pareto_crosscanvas.png and .pdf")
