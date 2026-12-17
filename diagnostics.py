"""Prediction-level controls used in Figures 9 and 10 and Table 6."""

import numpy as np
import torch

from metrics import CONDITION_KEYS


def derangement(n, rng):
    if n < 2:
        raise ValueError("At least two trials per class are required.")
    while True:
        order = rng.permutation(n)
        if (order != np.arange(n)).all():
            return order


def plan(y, group, fold, repeats):
    donors = np.empty((repeats, len(y)), dtype=np.int64)
    windows = np.empty((repeats, len(y), 8), dtype=np.int64)
    for r in range(repeats):
        state, time = (
            np.random.default_rng([2026102211, group, fold, r, stream]) for stream in (0, 1)
        )
        for label in np.unique(y):
            ids = np.flatnonzero(y == label)
            donors[r, ids] = ids[derangement(len(ids), state)]
        for i in range(len(y)):
            windows[r, i] = derangement(8, time)
    return donors, windows


def _labels(model, eeg, meg, labels):
    if model.method != "CAMBER" or eeg.shape != meg.shape:
        raise ValueError("Use CAMBER with equally shaped EEG and MEG.")
    y = torch.as_tensor(labels, device=eeg.device)
    if y.shape != (len(eeg),) or not ((y == 0) | (y == 1) | (y == 2)).all():
        raise ValueError("Expected one class index (0, 1 or 2) per trial.")
    return y.long()


@torch.inference_mode()
def interventions(model, eeg, meg, labels, repeats=100):
    """Run on one complete block. Each returned tensor has shape (N, repeats, 3)."""
    y = _labels(model, eeg, meg, labels)
    n = len(y)
    if repeats < 1:
        raise ValueError("At least one repeat is required.")
    donors, windows = plan(y.cpu().numpy(), int(model.participant[1:]), model.fold, repeats)
    donors += n * np.arange(repeats)[:, None]
    donors = torch.as_tensor(donors.reshape(-1), device=eeg.device)
    windows = torch.as_tensor(windows.reshape(-1, 8), device=eeg.device)
    banks = [
        {k: v.repeat(repeats, 1, 1) for k, v in model.features(x, i).items()}
        for i, x in enumerate((eeg, meg))
    ]
    output = {}
    for key in CONDITION_KEYS:
        a, b = (bank.copy() for bank in banks)
        for features in (a, b):
            if key in ("selection_shuffle", "controller_shuffle", "both_shuffle"):
                features["controller"] = features["controller"][donors]
            if key in ("selection_shuffle", "branch_shuffle", "both_shuffle"):
                features["branch"] = features["branch"][donors]
        for bank, side in [(a, "eeg"), (b, "meg")]:
            if (
                key == f"pair_{side}_shuffle"
                or key.startswith("pair_joint_")
                or (key == "both_shuffle" and side == "meg")
            ):
                sequence = bank["pair"]
                bank["pair"] = sequence.gather(1, windows[..., None].expand_as(sequence))
        align = windows if key == "pair_joint_realigned" else None
        prob = model.decode(a, b, align=align)
        output[key] = prob.reshape(repeats, n, 3).transpose(0, 1)
    return output


@torch.inference_mode()
def sensor_drop(model, eeg, meg, labels, batch_channels=4):
    """Zero one channel per copy and return true-class probability drops in pp (N, 2, 64)."""
    y = _labels(model, eeg, meg, labels)
    if batch_channels < 1:
        raise ValueError("batch_channels must be positive.")
    n = len(y)
    rows = torch.arange(n, device=y.device)
    clean = model(eeg, meg)[rows, y].double()
    drop = clean.new_empty(n, 2, 64)
    for side in range(2):
        for start in range(0, 64, batch_channels):
            size = min(batch_channels, 64 - start)
            inputs = [x.repeat(size, 1, 1) for x in (eeg, meg)]
            for j in range(size):
                inputs[side][j * n : (j + 1) * n, start + j, :] = 0.0
            masked = model(*inputs).reshape(size, n, 3)[:, rows, y]
            drop[:, side, start : start + size] = 100 * (clean - masked.double()).T
    return drop
