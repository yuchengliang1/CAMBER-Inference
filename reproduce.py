"""Recompute Tables 3–6 and B1 and draw Figures 4–10."""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figures import fig04, fig05, fig06, fig07, fig08, fig09, fig10
from tables import build_tables

ROOT = Path(__file__).resolve().parent


def gate_statistics(data):
    counts = data["branch_counts"]
    # Count ordered pairs of different trials from the same block.
    pairs = counts.T @ counts - np.diag(counts.sum(axis=0))
    n = counts.sum()
    quantiles = (
        np.quantile(data["sorted_branch_max"].astype(float), [0.05, 0.25, 0.50, 0.75, 0.95]) * 100
    )
    box = dict(zip(("whislo", "q1", "med", "q3", "whishi"), quantiles, strict=True))
    hist = data["expert_histogram"]
    return dict(
        within_block_branch_pair_pct_by_reference=100 * pairs / pairs.sum(1, keepdims=True),
        within_block_pairs_total=int(pairs.sum() // 2),
        within_block_pairs_different=int((pairs.sum() - pairs.trace()) // 2),
        temporal_mean_pct=100 * data["temporal_sum"] / n,
        temporal_within_trial_median_peak_pct=100
        * np.median(data["sorted_temporal_max"].astype(float), axis=0),
        expert_product_leading_windows_per_trial_counts=hist,
        expert_both_lead_n_trials=int(hist[1:-1].sum()),
        peak_box={**box, "fliers": []},
        branch_peak_p05_p95_pct=quantiles[[0, 4]],
        branch_median_peak_pct=box["med"],
    )


def draw(source, output, scores, interventions):
    output.mkdir(exist_ok=True, parents=True)
    with np.load(source / "panels.npz", allow_pickle=False) as data:
        confusions = data["confusions"]
        gates = gate_statistics(data)
        shared, recovered = data["shared_errors"]
        paired = dict(
            total=int(confusions[0].sum()),
            shared_errors=int(shared),
            recovered=int(recovered),
            comparisons=dict(
                zip(["broad_fusion", "matched_concat"], data["paired_correctness"], strict=True)
            ),
        )
    for fn, values in [
        (fig04.absolute_accuracy, scores),
        (fig05.render, scores),
        (fig06.compact_confusion, confusions),
        (fig07.mechanism, gates),
        (fig08.complementarity, paired),
        (fig09.frozen_interventions, interventions),
    ]:
        with plt.rc_context():
            fn(values, output)

    with np.load(source / "sensors.npz", allow_pickle=False) as z, plt.rc_context():
        limit, center = fig10.maps(
            z["drop_pp"].mean(0),
            z["channel_names"],
            z["class_names"],
            z["display_xy"],
            z["has_position"],
            output / "Figure_10.png",
        )
    print(f"Figure 10 pooled median = {center:+.4f} pp, limits = +/-{limit:g} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, default=ROOT / "summaries")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    scores, interventions = build_tables(args.summaries, args.output / "tables")
    print(f"CAMBER mean accuracy = {scores['CAMBER'].mean():.2f}%")
    draw(args.summaries, args.output / "figures", scores, interventions)
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
