# CAMBER

A PyTorch implementation of **Conditioned Aggregation of Multi-Branch EEG–MEG Representations** for three-class motor imagery. The primary decoder has 2,703 fitted parameters. The five-fold benchmark contains 60 fold-specific weight bundles.

## Reproduce the quantitative results

From this directory, in a Python 3.10 environment, run

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

This reads the four files in `summaries/`, recomputes the statistics and writes seven figures (PDF and PNG) and five tables (CSV) under `results/`. Use `--output another_folder` to keep the supplied outputs intact. The reference run used Python 3.10.20 and PyTorch 2.13.0 on CPU.

| Result | Computation |
| --- | --- |
| Figure 4 and Table 3 | Pool correct counts over five folds per participant, then compare mean accuracies and bootstrap intervals. |
| Figure 5 and Table 4 | Subtract each control accuracy from CAMBER within participant. The four components are descriptive. |
| Figure 6 | Normalize each row of the pooled confusion matrices by its true-class count. |
| Figure 7 | Count within-block pairs of dominant branches and summarize temporal, branch and expert weights. |
| Table 5 | Subtract the primary accuracy from each sensitivity setting within participant. |
| Figure 8 | Count recoveries among shared errors and tabulate paired correctness. |
| Figure 9 and Table 6 | Compute the change from unmodified accuracy and true-class cross-entropy over 100 repeats. |
| Figure 10 | Zero one channel at a time. Average the true-class probability drop by class within participant, then average across participants. White marks the pooled median over displayed sensors and classes. |
| Table B1 | Compute column means before rounding individual accuracies to two decimals. |

The reference result is **1,359 / 1,800 correct (75.50%, 95% CI 70.72–80.67%)**. The paired bootstrap uses 10,000 resamples with seed 20261025. The two-sided sign-flip test enumerates all 4,096 sign patterns. Holm adjustment is applied separately to nine model contrasts and eight interventions. Differences in accuracy are in percentage points (pp).

## Inspect a fold and run inference

```bash
python predict.py --weights weights/P01/fold0.pt
python predict.py --weights weights/P01/fold0.pt --input paired.npz --output predictions.npz
```

The first command prints the selected scale, model size and channel order. The second reads two finite arrays, `eeg` and `meg`, each shaped `(N, 64, 1000)` in trial, channel, sample order (four seconds at 250 Hz). The model applies the stored channel RMS. Optional string arrays `eeg_channel_names` and `meg_channel_names` enable order checks. Match the bundle to the participant and held-out fold. Class indices 0, 1 and 2 denote left hand, right hand and both feet.

```python
from camber import load_model
from predict import read_pair

model = load_model("weights/P01/fold0.pt")
eeg, meg = read_pair("paired.npz", model)
out = model(eeg, meg, details=True)
print(out["prob"], out["prob"].argmax(1))
```

`camber.py` computes spectral projections and window log-variance features, encodes four branches, applies the calibrated gates and mixes the two routes. With `details=True`, CAMBER exposes

| Key | Shape | Meaning |
| --- | --- | --- |
| `prob`, `structured`, `anchor` | N × 3 | Final, structured and Anchor class probabilities |
| `expert` | N × 8 × 2 | Product and difference expert weights |
| `alpha` | N × 8 × 4 | Window weights per branch |
| `g` | N × 4 | Branch weights in EEG, MEG, paired, fusion order |
| `mixing` | N × 1 | Coefficient on the structured route |

Each bundle contains CAMBER and eleven variant states. For example, pass `--method matched_concat` to the command line or `method="uniform_temporal"` to `load_model`. The variant names match the method keys in Table 4. The `anchor` and `structured` entries are read from the primary model's outputs.

## From predictions to figures

`evaluation.py` connects the forward pass to the summaries. `diagnostics.py` implements within-class state reassignment, window permutations, realignment and single-channel occlusion. The scoring and plotting code is in `metrics.py`, `tables.py`, `reproduce.py` and `figures/`.

| Summary | Contents |
| --- | --- |
| `fold_counts.csv` | Fold size, selected κ and correct counts for each method |
| `interventions.csv` | Participant-level accuracies and cross-entropies by condition |
| `panels.npz` | Confusion and overlap counts, branch frequencies, pooled maxima and expert histograms |
| `sensors.npz` | Class labels, channel order, display coordinates and mean probability drops in pp |

To compute a separate set of summaries from aligned evaluation blocks, use

```bash
python evaluation.py --blocks blocks --output evaluated
python reproduce.py --summaries evaluated --output evaluated_results
```

The block layout mirrors `weights/` with paths such as `blocks/P01/fold0.npz`. Each file uses the paired input format above plus a class vector `y` and one aligned prediction vector `pred_<key>` per external benchmark and sensitivity setting. The complete list of comparison keys is `evaluation.COMPARATORS`. These vectors have length N and values in {0, 1, 2}. The bundled summaries already contain the benchmark counts used by the default command.
