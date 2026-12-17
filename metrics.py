"""All comparisons are paired in the same participant order."""

from itertools import product
import csv
import numpy as np

CONDITION_KEYS = (
    "clean",
    "selection_shuffle",
    "controller_shuffle",
    "branch_shuffle",
    "pair_meg_shuffle",
    "pair_eeg_shuffle",
    "pair_joint_unaligned",
    "both_shuffle",
    "pair_joint_realigned",
)

BOOT = np.random.default_rng(20261025).integers(0, 12, (10000, 12))
SIGNS = np.array(list(product((-1, 1), repeat=12)))


def ci(v):
    return np.quantile(v[BOOT].mean(1), [0.025, 0.975])


def exact(v):
    return np.mean(np.abs(SIGNS @ v) >= abs(v.sum()) - 1e-9)


def holm(p):
    order = np.argsort(p)
    values = np.asarray(p)[order] * np.arange(len(p), 0, -1)
    return np.minimum(1, np.maximum.accumulate(values))[np.argsort(order)]


def write(path, cols, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols.split())
        w.writerows(rows)


EEGNET = [
    "broad_eeg",
    "broad_meg",
    "band_eeg",
    "band_meg",
    "broad_decision",
    "broad_fusion",
    "band_decision",
    "band_fusion",
]
OTHER = ["csp_eeg", "csp_meg", "csp_fusion", "transformer"]
EXTERNAL = ["CAMBER", *EEGNET[:4], *OTHER[:2], *EEGNET[4:], *OTHER[2:], "extended"]
CONTROL = [
    "matched_concat",
    "no_bidirectional_path_controller",
    "uniform_temporal",
    "fixed_branch_gate",
    "fixed_anchor_mixing",
    "static_temporal",
    "static_branch",
    "static_both",
    "no_anchor",
]
COMP = ["eeg_only", "meg_only", "anchor", "structured"]
SENS = ["lr006", "lr018", "epochs80", "epochs160", "dropout015", "dropout030", "wd0003", "wd003"]
APPENDIX = ["CAMBER", "matched_concat", "broad_fusion", "no_anchor", *OTHER]
CONDITIONS = [
    "Unmodified prediction",
    "Selection-state reassignment",
    "Controller-state reassignment",
    "Branch-marker reassignment",
    "MEG paired-token permutation",
    "EEG paired-token permutation",
    "Joint paired tokens, unaligned",
    "Selection and MEG paired tokens",
    "Joint realignment control",
]
