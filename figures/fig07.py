import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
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


def mechanism(data, output):
    style()
    rng = np.arange(4)
    pair_pct = np.array(data["within_block_branch_pair_pct_by_reference"])
    distinct_pairs = data["within_block_pairs_total"]
    different_pairs = data["within_block_pairs_different"]
    temporal_mean = np.array(data["temporal_mean_pct"])
    temporal_peak = np.array(data["temporal_within_trial_median_peak_pct"])
    product_wins = np.array(data["expert_product_leading_windows_per_trial_counts"])
    both_lead = int(data["expert_both_lead_n_trials"])
    trials = int(product_wins.sum())
    blue, orange = "#264a70", "#c47843"
    fig = plt.figure(figsize=(8.5, 5.7))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 1.23],
        left=0.09,
        right=0.975,
        bottom=0.092,
        top=0.845,
        wspace=0.34,
        hspace=0.57,
    )
    left = grid[0, 0].subgridspec(1, 2, width_ratios=[4.9, 0.86], wspace=0.13)
    right = grid[0, 1].subgridspec(1, 4, width_ratios=[7.5, 0.28, 1.25, 3.05], wspace=0.085)
    a = fig.add_subplot(left[0, 0])
    a_peak = fig.add_subplot(left[0, 1])
    b = fig.add_subplot(right[0, 0])
    cbar = fig.add_subplot(right[0, 1])
    b_peak = fig.add_subplot(right[0, 3], sharey=b)
    c = fig.add_subplot(grid[1, :])

    for ax, title in [
        (a, "(a) Dominant branches within blocks"),
        (b, "(b) Temporal weighting"),
        (c, "(c) Expert weighting within trials"),
    ]:
        ax.text(
            0,
            1.30 if ax in (a, b) else 1.21,
            title,
            transform=ax.transAxes,
            fontsize=10.1,
            fontweight="bold",
            ha="left",
            va="bottom",
        )

    pair_cmap = LinearSegmentedColormap.from_list("branch_pair_gray_teal", ["#F2F6F5", "#5E8C88"])
    a.imshow(pair_pct, aspect="auto", cmap=pair_cmap, vmin=20, vmax=30)
    branches_short = ["EEG", "MEG", "Paired", "Bidir."]
    a.set(
        xlabel="Dominant branch of other trial",
        ylabel="Dominant branch of reference trial",
        xticks=rng,
        xticklabels=branches_short,
        yticks=rng,
        yticklabels=branches_short,
    )
    a.tick_params(axis="both", labelsize=8.5, length=2)
    for axis_labels in (a.get_xticklabels(), a.get_yticklabels()):
        for label, color in zip(axis_labels, COLORS):
            label.set_color(color)
            label.set_fontweight("semibold")
    for row, col in np.ndindex(pair_pct.shape):
        a.text(
            col, row, f"{pair_pct[row, col]:.1f}%", ha="center", va="center", fontsize=9, color=INK
        )
    for diagonal in rng:
        a.add_patch(
            Rectangle(
                (diagonal - 0.5, diagonal - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#64748B",
                linewidth=0.75,
                linestyle=(0, (2.5, 2)),
            )
        )
    a.text(
        0,
        1.035,
        f"Different branches in {100 * different_pairs / distinct_pairs:.1f}% of pairs",
        transform=a.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.3,
        color=INK,
    )
    peak_edge, peak_median = "#64748B", "#1E293B"
    a_peak.bxp(
        [data["peak_box"]],
        showfliers=False,
        widths=0.48,
        patch_artist=True,
        boxprops={"facecolor": to_rgba("#94A3B8", 0.35), "edgecolor": peak_edge},
        medianprops={"color": peak_median, "linewidth": 1.65},
        whiskerprops={"color": peak_edge},
        capprops={"color": peak_edge},
    )
    peak_floor = max(0, min(95, 5 * np.floor(data["branch_peak_p05_p95_pct"][0] / 5)))
    a_peak.set(
        xlim=(0.36, 1.64),
        xticks=[1],
        xticklabels=["Peak"],
        ylim=(peak_floor, 100),
        yticks=[peak_floor, 100],
    )
    a_peak.yaxis.tick_right()
    a_peak.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    a_peak.tick_params(axis="y", labelsize=6.8, length=2, pad=1.4)
    a_peak.tick_params(axis="x", length=0)
    for edge in ("top", "left"):
        a_peak.spines[edge].set_visible(False)
    a_peak.spines["bottom"].set_color("#7a8991")
    a_peak.spines["right"].set_color("#7a8991")
    a_peak.text(
        0.5,
        1.085,
        f"{data['branch_median_peak_pct']:.1f}%",
        color=peak_median,
        fontweight="bold",
        fontsize=8.4,
        transform=a_peak.transAxes,
        ha="center",
        va="bottom",
    )
    a_peak.text(
        0.5,
        1.015,
        "median",
        color=INK,
        fontsize=7.2,
        transform=a_peak.transAxes,
        ha="center",
        va="bottom",
    )

    heat = b.imshow(temporal_mean, aspect="auto", cmap="RdBu_r", vmin=10, vmax=15)
    b.set(
        xticks=np.arange(8),
        xticklabels=np.arange(1, 9),
        xlabel="Window (0.5 s each)",
        yticks=rng,
        yticklabels=["EEG", "MEG", "Paired", "Bidirectional"],
    )
    b.set_title("Mean weight by window (%)", loc="left", fontsize=8.4, pad=6)
    for row, col in np.ndindex(4, 8):
        b.text(
            col,
            row,
            f"{temporal_mean[row, col]:.1f}",
            ha="center",
            va="center",
            fontsize=7.7,
            color=INK,
        )
    cb = fig.colorbar(heat, cax=cbar, ticks=[10, 12.5, 15])
    cb.ax.tick_params(labelsize=7.3, length=2)
    b_peak.barh(rng, temporal_peak, height=0.54, color=COLORS, alpha=0.85)
    b_peak.axvline(12.5, color="#5c6c75", ls=(0, (3, 2)), lw=0.85)
    b_peak.set(xlim=(0, 50), xticks=[0, 20, 40], xlabel="Weight (%)")
    b_peak.set_title("Median peak", loc="left", fontsize=8.4, pad=6)
    b_peak.tick_params(axis="y", left=False, labelleft=False)
    b_peak.tick_params(axis="x", labelsize=7.3, length=2)
    polish(b_peak)
    for row, value in enumerate(temporal_peak):
        b_peak.text(value + 0.65, row, f"{value:.1f}", ha="left", va="center", fontsize=7.4)

    window_numbers = np.arange(len(product_wins))
    percent = 100 * product_wins / trials
    c.bar(
        window_numbers,
        percent,
        width=0.76,
        color=["#7297ad"] + [blue] * (len(window_numbers) - 2) + [orange],
        alpha=0.86,
        zorder=3,
    )
    c.text(
        0,
        1.04,
        f"Both experts led in {both_lead:,}/{trials:,} trials ({100 * both_lead / trials:.1f}%)",
        transform=c.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.3,
        color=INK,
    )
    for label_x, label_y in zip(window_numbers, percent):
        c.text(label_x, label_y + 0.75, f"{label_y:.1f}", ha="center", va="bottom", fontsize=7.7)
    c.set(
        ylabel="Trials (%)",
        xlabel="Windows led by product expert (of 8)",
        xticks=window_numbers,
        xlim=(-0.6, window_numbers[-1] + 0.6),
        ylim=(0, max(35, percent.max() + 4)),
    )
    polish(c, "y")

    save(fig, "Figure_07", output=output)
