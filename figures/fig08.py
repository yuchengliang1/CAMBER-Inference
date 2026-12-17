from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np

INK = "#253642"
GRID = "#dce3e7"
SOFT_BLUE = "#DCE8EF"
SOFT_ORANGE = "#F2E4DA"
SOFT_GRAY = "#ECEFF1"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11,
            "axes.labelsize": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def save(
    fig,
    output: Path,
    name: str,
    *,
    preview: bool = False,
    pad_inches: float = 0.08,
    min_width: float | None = None,
):
    output.mkdir(parents=True, exist_ok=True)
    path = output / name
    bounds = "tight"
    if min_width is not None:
        fig.canvas.draw()
        tight = fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad_inches)
        bounds = Bbox.from_bounds(tight.x0, tight.y0, max(tight.width, min_width), tight.height)
    fig.savefig(path, dpi=240, bbox_inches=bounds, pad_inches=pad_inches)
    if preview:
        fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches=bounds, pad_inches=pad_inches)
    plt.close(fig)


def panel(ax, letter, title, *, title_x=0.0):
    ax.set_title(
        f"({letter.lower()})  {title}",
        loc="left",
        x=title_x,
        ha="left",
        fontweight="bold",
        pad=8,
    )


def paired_correctness_matrix(ax, matrix, letter, title, net_trials, total_trials):
    """Draw a paired correctness matrix with muted, outcome-specific fills."""
    fills = (
        (SOFT_GRAY, SOFT_ORANGE),
        (SOFT_BLUE, SOFT_GRAY),
    )
    for row in range(2):
        for column in range(2):
            y = 1 - row
            ax.add_patch(
                Rectangle(
                    (column, y),
                    1,
                    1,
                    facecolor=fills[row][column],
                    edgecolor="white",
                    linewidth=1.5,
                )
            )
            count = int(matrix[row, column])
            percent = 100 * count / total_trials
            ax.text(
                column + 0.5,
                y + 0.5,
                f"{count}\n{percent:.1f}%",
                ha="center",
                va="center",
                color=INK,
                fontsize=9,
                fontweight="bold",
                linespacing=1.35,
            )
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5], ["Comparator\nincorrect", "Comparator\ncorrect"])
    ax.set_yticks([1.5, 0.5], ["CAMBER incorrect", "CAMBER correct"])
    ax.tick_params(length=0, labelsize=8, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    net_pp = 100 * net_trials / total_trials
    panel(ax, letter, title)
    return f"Net CAMBER gain: {net_trials:+d} trials ({net_pp:+.2f} pp)"


def complementarity(data, output):
    style()
    total_trials = data["total"]
    shared_errors = data["shared_errors"]
    rescued = data["recovered"]
    remaining = shared_errors - rescued
    if not 0 < shared_errors <= total_trials:
        raise ValueError("Undefined recovery rate")

    def matrix_for(key):
        matrix = np.array(data["comparisons"][key])
        if matrix.sum() != total_trials:
            raise ValueError("Paired trial count mismatch")
        return matrix, int(matrix[1, 0] - matrix[0, 1])

    comparisons = [
        ("broad_fusion", "EEGNet feature fusion"),
        ("matched_concat", "Interaction concatenation"),
    ]
    matrices = [matrix_for(key) for key, _ in comparisons]

    fig = plt.figure(figsize=(7.2, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.72, 2.2], hspace=0.20, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, :])
    rescued_pct = 100 * rescued / shared_errors
    remaining_pct = 100 * remaining / shared_errors
    ax_a.barh(0, rescued_pct, color=SOFT_BLUE, edgecolor="white", linewidth=1.2, height=0.50)
    ax_a.barh(
        0,
        remaining_pct,
        left=rescued_pct,
        color=SOFT_GRAY,
        edgecolor="white",
        linewidth=1.2,
        height=0.50,
    )
    ax_a.text(
        rescued_pct / 2,
        0,
        f"CAMBER correct\n{rescued} ({rescued_pct:.1f}%)",
        ha="center",
        va="center",
        color=INK,
        fontsize=8.5,
        weight="bold",
    )
    ax_a.text(
        rescued_pct + remaining_pct / 2,
        0,
        f"Still incorrect\n{remaining} ({remaining_pct:.1f}%)",
        ha="center",
        va="center",
        color=INK,
        fontsize=8.5,
        weight="bold",
    )
    ax_a.set_yticks([])
    ax_a.set_ylim(-0.4, 0.4)
    ax_a.set_xlim(0, 100)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Share of trials misclassified by both broadband EEGNet unimodal models (%)")
    ax_a.grid(axis="x", color=GRID, lw=0.65)
    ax_a.set_axisbelow(True)
    panel(ax_a, "A", "Recovery among shared errors")

    matrix_axes = []
    for col, ((_, title), (matrix, net_trials)) in enumerate(zip(comparisons, matrices)):
        subgrid = gs[1, col].subgridspec(2, 1, height_ratios=[1.0, 0.15], hspace=0.04)
        ax_matrix = fig.add_subplot(subgrid[0, 0])
        matrix_axes.append(ax_matrix)
        ax_gain = fig.add_subplot(subgrid[1, 0])
        gain_text = paired_correctness_matrix(
            ax_matrix,
            matrix,
            "BC"[col],
            title,
            net_trials,
            total_trials,
        )
        ax_matrix.set_title(
            f"({'bc'[col]})  {title}", loc="left", fontsize=9, fontweight="bold", pad=8
        )
        ax_gain.axis("off")
        ax_gain.text(0.5, 0.55, gain_text, ha="center", va="center", fontsize=8.5, color=INK)

    # Align both the top plot area and its heading with the lower matrix panels.
    # Resolve constrained layout first, then place the top axes over their shared span.
    fig.canvas.draw()
    top_position = ax_a.get_position()
    left = matrix_axes[0].get_position().x0
    right = matrix_axes[-1].get_position().x1
    fig.set_layout_engine(None)
    ax_a.set_position((left, top_position.y0, right - left, top_position.height))
    # Keep right-side clearance when the abbreviated title shortens the tight bounds.
    save(fig, output, "Figure_08.pdf", preview=True, pad_inches=0.18, min_width=7.75)
