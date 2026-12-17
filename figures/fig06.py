import matplotlib.pyplot as plt
import numpy as np

INK, GRAY, GRID = "#22313b", "#89949b", "#e1e7eb"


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


def compact_confusion(matrices, output):
    style()
    fig = plt.figure(figsize=(7.2, 2.3))
    grid = fig.add_gridspec(
        1,
        4,
        width_ratios=[1, 1, 1, 0.045],
        left=0.19,
        right=0.94,
        top=0.80,
        bottom=0.25,
        wspace=0.22,
    )
    titles = ["(a) CAMBER", "(b) Equal branch weights", "(c) Broad EEGNet fusion"]
    xlabels = ["Left\nhand (0)", "Right\nhand (1)", "Both\nfeet (2)"]
    for k, (matrix, title) in enumerate(zip(matrices, titles)):
        ax = fig.add_subplot(grid[0, k])
        percent = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        im = ax.imshow(percent, vmin=0, vmax=100, cmap="Blues", aspect="equal")
        ax.set_xticks(range(3), xlabels, fontsize=6.8)
        ax.set_yticks(
            range(3),
            ["Left-hand (0)", "Right-hand (1)", "Both-feet (2)"] if k == 0 else [""] * 3,
            fontsize=6.8,
        )
        if k == 0:
            ax.set_ylabel("True class", fontsize=8, labelpad=9)
        ax.set_title(title, fontsize=8.1, fontweight="bold", pad=7)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        for row, col in np.ndindex(3, 3):
            ax.text(
                col,
                row,
                f"{percent[row, col]:.1f}%",
                ha="center",
                va="center",
                fontsize=7.6,
                color="white" if percent[row, col] >= 50 else INK,
                fontweight="bold" if row == col else "normal",
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(grid[0, 3]), ticks=[0, 50, 100])
    cb.ax.tick_params(labelsize=6.8, length=2)
    cb.set_label("Within true class (%)", fontsize=7.0, labelpad=3)
    fig.text(0.56, 0.065, "Predicted class", ha="center", va="bottom", fontsize=8)
    save(fig, "Figure_06", output, pad_inches=0.16)
    return [m.tolist() for m in matrices]
