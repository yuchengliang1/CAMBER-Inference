"""From one fold's predictions to the four summary files consumed by reproduce.py."""

import argparse
from pathlib import Path

import numpy as np
import torch

from camber import CAMBER
from diagnostics import interventions, sensor_drop
from metrics import COMP, CONTROL, EXTERNAL, SENS, CONDITION_KEYS, write
from predict import read_pair

ROOT = Path(__file__).resolve().parent
COMPARATORS = [*SENS, *EXTERNAL[1:]]
METHODS = ["CAMBER", *CONTROL, *COMP, *COMPARATORS]


@torch.inference_mode()
def evaluate_block(bundle, eeg, meg, labels, comparisons):
    """Evaluate one held-out block. Comparators supply one aligned class index per trial."""
    model = CAMBER(bundle).eval()
    result = model(eeg, meg, details=True)
    classes = {
        k: result[v].argmax(1).numpy()
        for k, v in [("CAMBER", "prob"), ("anchor", "anchor"), ("structured", "structured")]
    }
    for key in [*CONTROL, "eeg_only", "meg_only"]:
        classes[key] = CAMBER(bundle, key).eval()(eeg, meg).argmax(1).numpy()
    for key in COMPARATORS:
        values = np.asarray(comparisons[key])
        if values.shape != labels.shape or not np.isin(values, [0, 1, 2]).all():
            raise ValueError(f"Invalid comparison predictions for {key}")
        classes[key] = values.astype(int)
    return dict(
        person=bundle["participant"],
        fold=bundle["fold"],
        kappa=bundle["kappa"],
        y=labels,
        predicted=classes,
        g=result["g"].numpy(),
        alpha=result["alpha"].numpy(),
        expert=result["expert"].numpy(),
        drop=sensor_drop(model, eeg, meg, labels).numpy(),
        conditions={k: p.numpy() for k, p in interventions(model, eeg, meg, labels).items()},
    )


def panel_statistics(blocks):
    """Compute the pooled confusion, error-overlap, and gate summaries in Figures 6–8."""
    confusions = np.zeros((3, 3, 3), dtype=int)
    shared = np.zeros(2, dtype=int)
    overlaps = np.zeros((2, 2, 2), dtype=int)
    branch_counts = []
    for block in blocks:
        y, pred = block["y"], block["predicted"]
        for j, k in enumerate(("CAMBER", "fixed_branch_gate", "broad_fusion")):
            np.add.at(confusions[j], (y, pred[k]), 1)
        correct = pred["CAMBER"] == y
        missed = (pred["broad_eeg"] != y) & (pred["broad_meg"] != y)
        shared += [missed.sum(), (missed & correct).sum()]
        for j, k in enumerate(("broad_fusion", "matched_concat")):
            np.add.at(overlaps[j], (correct.astype(int), (pred[k] == y).astype(int)), 1)
        branch_counts.append(np.bincount(block["g"].argmax(-1), minlength=4))
    gates = np.concatenate([b["g"] for b in blocks])
    temporal = np.concatenate([b["alpha"] for b in blocks])
    product = np.concatenate([b["expert"][..., 0] for b in blocks])
    return dict(
        confusions=confusions,
        shared_errors=shared,
        paired_correctness=overlaps,
        branch_counts=np.stack(branch_counts),
        sorted_branch_max=np.sort(gates.max(-1)),
        temporal_sum=temporal.astype(float).sum(0).T,
        sorted_temporal_max=np.sort(temporal.max(1), axis=0),
        expert_histogram=np.bincount((product > 0.5).sum(1), minlength=9),
    )


def summarize(blocks, output):
    """Pool predictions within each participant before comparing participants."""
    blocks = sorted(blocks, key=lambda b: (b["person"], b["fold"]))
    counts, conditions, maps = [], [], []
    for b in blocks:
        y = b["y"]
        counts.append(
            [
                b["person"],
                b["fold"],
                b["kappa"],
                len(y),
                *((b["predicted"][k] == y).sum() for k in METHODS),
            ]
        )
    for person in sorted({b["person"] for b in blocks}):
        group = [b for b in blocks if b["person"] == person]
        y = np.concatenate([b["y"] for b in group])
        for key in CONDITION_KEYS:
            prob = np.concatenate([b["conditions"][key] for b in group])
            correct = prob.argmax(2) == y[:, None]
            true_prob = np.take_along_axis(prob, y[:, None, None], axis=2)
            conditions.append(
                [person, key, 100 * correct.mean(), -np.log(true_prob.clip(1e-12)).mean()]
            )
        drop = np.concatenate([b["drop"] for b in group])
        maps.append(np.stack([drop[y == c].mean(0) for c in range(3)], axis=1))

    output.mkdir(parents=True, exist_ok=True)
    write(output / "fold_counts.csv", "participant fold kappa n " + " ".join(METHODS), counts)
    write(
        output / "interventions.csv",
        "participant condition accuracy_pct cross_entropy",
        conditions,
    )
    np.savez_compressed(output / "panels.npz", **panel_statistics(blocks))
    with np.load(ROOT / "summaries/sensors.npz", allow_pickle=False) as z:
        layout = {k: z[k] for k in ("channel_names", "class_names", "display_xy", "has_position")}
    np.savez_compressed(output / "sensors.npz", **layout, drop_pp=np.stack(maps))


def run_blocks(folder):
    for path in sorted((ROOT / "weights").glob("P*/fold*.pt")):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        pair = folder / path.parent.name / path.with_suffix(".npz").name
        eeg, meg = read_pair(pair, CAMBER(bundle))
        with np.load(pair, allow_pickle=False) as z:
            labels = z["y"]
            if (
                labels.shape != (len(eeg),)
                or not np.isin(labels, [0, 1, 2]).all()
                or min((labels == c).sum() for c in range(3)) < 2
            ):
                raise ValueError(f"Check the class indices in {pair}")
            comparisons = {k: z["pred_" + k] for k in COMPARATORS}
        print(path.parent.name, path.stem, flush=True)
        yield evaluate_block(bundle, eeg, meg, labels.astype(int), comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluated"))
    args = parser.parse_args()
    if args.output.resolve() == (ROOT / "summaries").resolve():
        parser.error("Select a new folder to preserve the bundled summaries.")
    torch.set_num_threads(1)
    summarize(run_blocks(args.blocks), args.output)
