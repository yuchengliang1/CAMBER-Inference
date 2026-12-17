from metrics import ci
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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


def absolute_accuracy(accuracy, output):
    style()
    reference = accuracy["CAMBER"]
    specs = [
        ("Broadband EEGNet: EEG", "broad_eeg", "Broad_EEGNet_EEG", BLUE),
        ("Broadband EEGNet: MEG", "broad_meg", "Broad_EEGNet_MEG", BLUE),
        ("FBCSP-LDA: EEG", "csp_eeg", None, BLUE),
        ("FBCSP-LDA: MEG", "csp_meg", None, BLUE),
        ("Broadband EEGNet feature fusion", "broad_fusion", "Broad_EEGNet_concat", ORANGE),
        ("Bimodal FBCSP-LDA fusion", "csp_fusion", None, ORANGE),
        ("Cross-modal Transformer", "transformer", None, ORANGE),
        ("CAMBER", "CAMBER", "Full", TEAL),
    ]
    positions = np.array([0.6, 1.6, 2.6, 3.6, 5.7, 6.7, 7.7, 9.7])
    jitter = np.array([-0.16, 0.08, -0.04, 0.16, -0.12, 0.04, 0.12, -0.08, 0.0, -0.18, 0.18, 0.02])
    fig = plt.figure(figsize=(9.8, 4.35))
    left = fig.add_axes([0.31, 0.16, 0.255, 0.68])
    right = fig.add_axes([0.675, 0.16, 0.245, 0.68], sharey=left)
    for ax in (left, right):
        for low, high, title, color in [
            (-0.7, 4.1, "Unimodal decoding", BLUE),
            (4.5, 8.2, "Conventional & attention fusion", ORANGE),
            (8.6, 10.2, "Proposed model", TEAL),
        ]:
            ax.axhspan(low, high, color=color, alpha=0.065, lw=0)
            if ax is left:
                ax.text(
                    0.02,
                    low + 0.16,
                    title,
                    transform=ax.get_yaxis_transform(),
                    fontsize=10.0,
                    color=color,
                    va="top",
                    fontweight="bold",
                )
        polish(ax)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    for y, (label, key, _, color) in zip(positions, specs):
        values = accuracy[key]
        mean, ci95 = values.mean(), ci(values)
        assert np.all((values >= 45) & (values <= 100))
        left.scatter(
            values, y + jitter, s=20, facecolors="none", edgecolors=GRAY, lw=0.75, zorder=3
        )
        left.plot(ci95, [y, y], color=color, lw=1.8, solid_capstyle="round", zorder=4)
        left.scatter(
            [mean], [y], s=34, marker="D", color=color, edgecolors="white", lw=0.4, zorder=5
        )
        left.text(
            1.025,
            y,
            f"{mean:.2f}%",
            transform=left.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10,
            color=color,
            fontweight="bold" if key == "CAMBER" else "normal",
        )
        if key == "CAMBER":
            right.text(
                0.5,
                y,
                "Reference",
                transform=right.get_yaxis_transform(),
                ha="center",
                va="center",
                color=TEAL,
                fontsize=10,
                fontweight="bold",
            )
        else:
            delta = reference - values
            gain, gain_ci = delta.mean(), ci(delta)
            right.scatter(
                delta, y + jitter, s=20, facecolors="none", edgecolors=GRAY, lw=0.75, zorder=3
            )
            right.plot(gain_ci, [y, y], color=color, lw=1.8, solid_capstyle="round", zorder=4)
            right.scatter(
                [gain], [y], s=34, marker="D", color=color, edgecolors="white", lw=0.4, zorder=5
            )
            right.text(
                1.025,
                y,
                f"+{gain:.2f}",
                transform=right.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=10,
                color=color,
            )
    left.set(
        yticks=positions,
        yticklabels=[r[0] for r in specs],
        ylim=(10.35, -0.75),
        xlim=(45, 100),
        xticks=[50, 60, 70, 80, 90, 100],
    )
    left.set_xlabel("Held-out-block accuracy (%)", fontsize=10)
    left.tick_params(axis="y", pad=7, labelsize=10)
    left.get_yticklabels()[-1].set_fontweight("bold")
    right.set(xlim=(-1, 28), xticks=[0, 5, 10, 15, 20, 25])
    right.set_xlabel("CAMBER \u2212 benchmark (pp)", fontsize=10)
    right.tick_params(axis="y", labelleft=False)
    right.axvline(0, color=GRAY, ls="--", lw=0.9, zorder=2)
    for ax, title in [(left, "(a) Absolute accuracy"), (right, "(b) Paired difference")]:
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=12)
    handles = [
        Line2D([], [], ls="none", marker="o", mfc="none", mec=GRAY, ms=4.5, label="Participant"),
        Line2D([], [], color=BLUE, marker="D", ms=4.5, lw=1.5, label="Mean and 95% bootstrap CI"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.63, 1.025),
        ncol=2,
        frameon=False,
        fontsize=10,
        handlelength=2.0,
    )
    save(fig, "Figure_04", output, pad_inches=0.12)
