"""Compute all reported accuracies from fold counts and paired block summaries."""

import csv
import numpy as np
from metrics import (
    ci,
    exact,
    holm,
    write,
    CONDITION_KEYS,
    APPENDIX,
    COMP,
    CONDITIONS,
    CONTROL,
    EXTERNAL,
    SENS,
)

BENCHMARKS = [
    "CAMBER",
    "Broadband EEGNet EEG",
    "Broadband EEGNet MEG",
    "Band EEGNet EEG",
    "Band EEGNet MEG",
    "FBCSP-LDA EEG",
    "FBCSP-LDA MEG",
    "Broadband EEGNet decision fusion",
    "Broadband EEGNet feature fusion",
    "Band EEGNet decision fusion",
    "Band EEGNet feature fusion",
    "Bimodal FBCSP-LDA",
    "Bidirectional cross-modal Transformer",
    "Extended EEGNet fusion",
]
CONTROLS = [
    "Interaction concatenation",
    "Without directional paths/controller",
    "Uniform temporal weights",
    "Equal branch weights",
    "Fixed Anchor mixing",
    "Static temporal weights",
    "Static branch weights",
    "Static weights on both",
    "Without Anchor",
    "Direct EEG variant",
    "Direct MEG variant",
    "Anchor",
    "Structured component",
]
SETTINGS = [
    "CAMBER",
    "Learning rate 0.006",
    "Learning rate 0.018",
    "80 epochs",
    "160 epochs",
    "Dropout 0.15",
    "Dropout 0.30",
    "Weight decay 0.0003",
    "Weight decay 0.03",
]


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def accuracy(source):
    rows = records(source / "fold_counts.csv")
    people = sorted({r["participant"] for r in rows})
    if len(people) != 12:
        raise ValueError("Expected 12 groups for the paired bootstrap.")
    methods = [*EXTERNAL, *CONTROL, *COMP, *SENS]
    scores = {k: [] for k in methods}
    for person in people:
        block = [r for r in rows if r["participant"] == person]
        if sorted(int(r["fold"]) for r in block) != list(range(5)):
            raise ValueError(f"Incomplete or duplicated folds for {person}")
        n = sum(int(r["n"]) for r in block)
        for method in methods:
            correct = sum(int(r[method]) for r in block)
            scores[method].append(100 * correct / n)
    return people, {key: np.array(v) for key, v in scores.items()}


def num(v):
    return f"{v:.2f}"


def interval(v):
    return [num(x) for x in ci(v)]


def build_tables(source, output):

    output.mkdir(exist_ok=True, parents=True)
    people, scores = accuracy(source)
    ref = scores["CAMBER"]
    base = "method label accuracy_pct low_pct high_pct"
    results = []
    for key, name in zip(EXTERNAL, BENCHMARKS, strict=True):
        v = scores[key]
        results.append([key, name, num(v.mean()), *interval(v)])
    write(output / "Table_03.csv", base, results)

    p = [exact(ref - scores[k]) for k in CONTROL]
    adjusted = dict(zip(CONTROL, holm(p), strict=True))
    results = []
    for key, name in zip(CONTROL + COMP, CONTROLS, strict=True):
        v = scores[key]
        diff = ref - v
        contrast = (
            [num(diff.mean()), *interval(diff), f"{adjusted[key]:.4f}"]
            if key in adjusted
            else [""] * 4
        )
        results.append([key, name, num(v.mean()), *interval(v), *contrast])
    write(output / "Table_04.csv", base + " gain_pp low_pp high_pp Holm_p", results)

    results = []
    for key, name in zip(["CAMBER", *SENS], SETTINGS, strict=True):
        diff = scores[key] - ref
        results.append([key, name, num(scores[key].mean()), num(diff.mean()), *interval(diff)])
    write(output / "Table_05.csv", "method setting accuracy_pct delta_pp low_pp high_pp", results)

    observations = records(source / "interventions.csv")
    lookup = {(r["participant"], r["condition"]): r for r in observations}
    if len(lookup) != len(observations):
        raise ValueError("Repeated intervention row.")

    def column(field):
        return np.array([[float(lookup[p, k][field]) for p in people] for k in CONDITION_KEYS])

    acc = column("accuracy_pct")
    ce = column("cross_entropy")
    np.testing.assert_allclose(acc[0], ref)
    effects = acc[0:1] - acc
    adjusted = holm([exact(row) for row in effects[1:]])
    plot = []
    results = []
    for i, name in enumerate(CONDITIONS):
        decrease = effects[i].mean()
        plot.append(dict(name=name, decrease=decrease, ce=ce[i].mean()))
        results.append(
            [
                name,
                num(acc[i].mean()),
                num(decrease),
                *interval(effects[i]),
                f"{ce[i].mean():.4f}",
                f"{adjusted[i-1]:.4f}" if i else "",
            ]
        )
    write(
        output / "Table_06.csv",
        "condition accuracy_pct decrease_pp low_pp high_pp cross_entropy Holm_p",
        results,
    )

    results = [[p, *(num(scores[k][i]) for k in APPENDIX)] for i, p in enumerate(people)]
    results.append(["Mean", *(num(scores[k].mean()) for k in APPENDIX)])
    write(output / "Table_B1.csv", "participant " + " ".join(APPENDIX), results)
    return scores, plot
