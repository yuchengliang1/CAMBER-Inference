from metrics import ci, CONTROL
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

COLORS = ["#337fa4", "#c47843", "#32877c", "#7564a2"]
INK = "#22313b"
GRID = "#dce5e9"
FUSION_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.1,
    "axes.titlesize": 8.7,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}
COMPARISON_GROUPS = [
    ("Interaction controls", ["Interaction concatenation", "No paths / controller"]),
    (
        "Aggregation controls",
        [
            "Uniform temporal weights",
            "Equal branch weights",
            "Fixed Anchor mixing",
            "Static temporal weights",
            "Static branch weights",
            "Static temporal and branch weights",
            "No Anchor",
        ],
    ),
]
ROW_NAMES = {
    "Interaction concatenation": "Interaction-concatenation replacement",
    "Static temporal weights": "Learned static temporal weights",
    "Static branch weights": "Learned static branch weights",
    "Static temporal and branch weights": "Learned static weights: both",
    "No paths / controller": "w/o directional paths/controller",
    "No Anchor": "w/o Anchor (retrained)",
}


def polish(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#7a8991")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, stem, formats=("pdf", "png"), output=None):
    for ext in formats:
        fig.savefig(
            output / f"{stem}.{ext}",
            dpi=320,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close(fig)


def style():
    plt.rcParams.update(FUSION_STYLE)


def performance(accuracy, output=None):
    style()
    fig, ax = plt.subplots(figsize=(7.45, 3.65))
    fig.subplots_adjust(left=0.36, right=0.967, top=0.89, bottom=0.14)
    reference = accuracy["CAMBER"]
    all_deltas = np.concatenate(
        [reference - accuracy[name] for _, names in COMPARISON_GROUPS for name in names]
    )
    low = 5 * np.floor(all_deltas.min() / 5)
    high = 5 * np.ceil(all_deltas.max() / 5)
    ax.set(xlim=(low, high), xlabel="CAMBER − comparator (pp)")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    polish(ax)
    ax.axvline(0, color=INK, lw=0.95, ls=(0, (4, 3)), zorder=2)
    rows, labels = [], []
    y = 0
    for (heading, methods), color in zip(COMPARISON_GROUPS, COLORS[2:]):
        ax.axhspan(y - 0.47, y + len(methods) + 0.48, color=color, alpha=0.079, lw=0, zorder=0)
        rows.append(y)
        labels.append(heading)
        for method in methods:
            y += 1
            rows.append(y)
            labels.append(ROW_NAMES.get(method, method))
            delta = reference - accuracy[method]
            mean = delta.mean()
            lo, hi = ci(delta)
            ax.scatter(
                delta,
                np.full(delta.size, y),
                s=15,
                edgecolor="#72838b",
                facecolor="none",
                alpha=0.8,
                linewidth=0.65,
                zorder=3,
            )
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - lo], [hi - mean]],
                fmt="D",
                ms=4.2,
                lw=1.3,
                capsize=2.1,
                color=color,
                zorder=4,
            )
        y += 1.25
    ax.set_yticks(rows, labels)
    group_names = {heading for heading, _ in COMPARISON_GROUPS}
    for tick in ax.get_yticklabels():
        if tick.get_text() in group_names:
            tick.set_fontweight("bold")
    ax.set_ylim(y - 0.65, -0.55)
    ax.tick_params(axis="y", length=2, color="#7a8991")
    handles = [
        Line2D(
            [], [], ls="none", marker="o", mfc="none", mec="#72838b", ms=4.4, label="Participant"
        ),
        Line2D([], [], color=INK, marker="D", ms=4.1, label="Mean and 95% bootstrap CI"),
        Line2D([], [], color=INK, lw=0.95, ls="--", label="Zero difference"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, columnspacing=1.4)
    save(fig, "Figure_05", ("pdf", "png"), output)


def render(acc, output):
    labels = [k for group, keys in COMPARISON_GROUPS for k in keys]
    performance(
        {"CAMBER": acc["CAMBER"], **{k: acc[v] for k, v in zip(labels, CONTROL, strict=True)}},
        output,
    )
