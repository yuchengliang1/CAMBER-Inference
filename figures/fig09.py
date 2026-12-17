import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

BLUE, ORANGE, TEAL = "#3B6E8C", "#C87D55", "#4A8B7C"
INK, GRAY, GRID = "#22313b", "#89949b", "#e1e7eb"


def polish(ax, axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(length=2.5, color=GRAY)
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, stem, output, *, pad_inches=0.08, bbox_inches="tight"):
    for ext in ("pdf", "png"):
        fig.savefig(
            output / f"{stem}.{ext}",
            dpi=320,
            facecolor="white",
            bbox_inches=bbox_inches,
            pad_inches=pad_inches,
        )
    plt.close(fig)


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )


def frozen_interventions(data, output):
    style()
    reference = next(r for r in data if r["name"] == "Unmodified prediction")
    rows = sorted([r for r in data if r is not reference], key=lambda r: -r["decrease"])
    colors = [
        (
            TEAL
            if r["name"] == "Joint realignment control"
            else (
                ORANGE
                if "reassignment" in r["name"] or r["name"].startswith("Selection and")
                else BLUE
            )
        )
        for r in rows
    ]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"width_ratios": [1, 1], "wspace": 0.27}
    )
    fig.subplots_adjust(left=0.226, right=0.811, top=0.77, bottom=0.16)
    axes[0].barh(y, [r["decrease"] for r in rows], color=colors, height=0.57, alpha=0.88)
    axes[0].axvline(0, color=GRAY, lw=0.9, ls="--", zorder=4)
    axes[0].set(xlim=(-0.4, 16.8), xticks=[0, 5, 10, 15], xlabel="Accuracy decrease (pp)")
    axes[0].set_yticks(y, [r["name"] for r in rows], fontsize=6.8)
    axes[0].invert_yaxis()
    for i, row in enumerate(rows):
        axes[0].text(
            row["decrease"] + 0.22,
            i,
            f"{row['decrease']:.2f}",
            ha="left",
            va="center",
            fontsize=7.0,
        )
    axes[1].barh(
        y, [r["ce"] - 0.85 for r in rows], left=0.85, color=colors, height=0.57, alpha=0.88
    )
    axes[1].axvline(reference["ce"], color="#56636c", ls="--", lw=1, zorder=4)
    axes[1].set(xlim=(0.85, 1.55), xticks=[0.85, 1.05, 1.25, 1.45], xlabel="Cross-entropy")
    for i, row in enumerate(rows):
        axes[1].text(
            row["ce"] + 0.006, i, f"{row['ce']:.4f}", ha="left", va="center", fontsize=6.8
        )
    axes[1].text(
        0.02,
        1.04,
        f"Unmodified ({reference['ce']:.4f})",
        transform=axes[1].transAxes,
        fontsize=6.8,
        color="#56636c",
    )
    for ax, title in zip(axes, ["(a) Accuracy decrease", "(b) Cross-entropy"]):
        ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", pad=22)
        polish(ax)
        ax.tick_params(axis="y", length=0)
    fig.legend(
        handles=[
            Patch(color=ORANGE, label="Selection-state reassignment"),
            Patch(color=BLUE, label="Within-trial permutation"),
            Patch(color=TEAL, label="Realignment control"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.411, 1.005),
        ncol=3,
        frameon=False,
        fontsize=6.9,
        handlelength=1.0,
        columnspacing=1.3,
    )
    save(fig, "Figure_09", output, bbox_inches=None)
    return rows
