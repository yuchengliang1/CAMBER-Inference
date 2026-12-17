"""Inspect a fold or export its class probabilities and gate values."""

import argparse
from pathlib import Path

import numpy as np
import torch
from camber import load_model


def read_pair(path, model):
    with np.load(path, allow_pickle=False) as z:
        for key in ("eeg", "meg"):
            names = key + "_channel_names"
            if names in z and z[names].tolist() != model.channels[key]:
                raise ValueError(f"Channel order differs for {key}.")
        return tuple(
            torch.from_numpy(z[key].astype(np.float32, copy=False)) for key in ("eeg", "meg")
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--method", default="CAMBER")
    parser.add_argument("--input", type=Path, help="NPZ containing eeg and meg")
    parser.add_argument("--output", type=Path, default=Path("predictions.npz"))
    args = parser.parse_args()
    model = load_model(args.weights, args.method)
    print(f"{model.method}  {model.participant}  fold {model.fold}  kappa={model.kappa:g}")
    print(f"Fitted parameters = {model.fitted_count:,}")
    if args.input is None:
        for key in ("eeg", "meg"):
            print(key, "(N, 64, 1000)", " ".join(model.channels[key]))
        return

    if args.output.suffix != ".npz" or args.output.resolve() == args.input.resolve():
        parser.error("Choose a separate .npz output path.")
    eeg, meg = read_pair(args.input, model)
    if len(eeg) != len(meg) or not len(eeg):
        parser.error("EEG and MEG must have equal nonzero trial counts.")
    parts = [model(eeg[i : i + 30], meg[i : i + 30], details=True) for i in range(0, len(eeg), 30)]
    output = {key: torch.cat([part[key] for part in parts]).numpy() for key in parts[0]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output, predicted=output["prob"].argmax(1))
    print(f"Saved {len(eeg)} predictions to {args.output}")


if __name__ == "__main__":
    main()
