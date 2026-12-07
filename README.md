# CAMBER-Inference

Minimal forward-classification implementation of CAMBER for paired EEG and MEG.

- `model.py`: spatial filters, representation branches, aggregation and prediction mixture.
- `predict.py`: load a checkpoint and classify supplied epochs.
- `weights/sub01` through `weights/sub12`: five participant-specific checkpoints each (`fold_0.pt` through `fold_4.pt`).

Each checkpoint contains all weights, channel scales, calibration buffers and expected channel names. No separate projection dictionary or calibration file is required. Each branch or aggregation role has its own linear spatial filters and window log-variance extractor. There is no shared 24-coordinate feature tensor followed by role-index selection in the forward pass. All parameters are frozen at inference.

The supplied spatial weights were transferred from the archived fixed projections, not newly learned by this export. The original feature-to-role relationships are preserved in the dedicated module weights and connections. This restructuring does not learn new spatial filters or discover a new role assignment.

## Branch-local feature extraction

After channel scaling and shared mu/beta frequency filtering, each modality has band signals of shape `(N, 2, 64, 1000)`. Dedicated spatial layers act directly on these signals. Each filtered output is divided into eight 125-sample windows; variance, a `1e-6` floor, and the natural logarithm yield `(N, 8, 2, K)` features. EEG and MEG have separate weights throughout.

| Module | Spatial filters per modality | Output per modality | Use |
| --- | --- | --- | --- |
| Direct | Separate `64 -> 2` layers for mu and beta | `(N, 8, 4)` after flattening bands | Modality-specific encoder |
| Interaction | Separate `64 -> 2` layers for mu and beta | `(N, 8, 4)` | Product/difference experts |
| EEG-to-MEG | Separate `64 -> 1` layers for mu and beta | `(N, 8, 2)` | Directional pair construction |
| MEG-to-EEG | Separate `64 -> 1` layers for mu and beta | `(N, 8, 2)` | Reverse directional pair construction |
| Anchor | One `64 -> 3` layer shared across bands | `(N, 8, 2, 3)` | Pool windows, concatenate bands and modalities into 12 inputs |
| Controller | One `64 -> 3` layer shared across bands | `(N, 8, 2, 3)` | Band averaging and concatenation for the unified gate |
| Branch marker | One `64 -> 4` layer shared across bands | `(N, 8, 2, 4)` | Branch weighting |
| Route marker | One `64 -> 2` layer shared across bands | `(N, 8, 2, 2)` | Anchor/structured probability mixture |

These modules deliver named features directly to their consumers. Frequency-band selection and window pooling remain explicit. Checkpoint format `camber_inference_v4` stores the dedicated filters and unified expert/temporal gate; update code and weights together when moving from an earlier version. Older checkpoint formats are rejected rather than silently using incomplete state.

## Unified expert and temporal gate

`ExpertTemporalGate` receives the concatenated, band-averaged EEG and MEG control features `(N, 8, 6)` and returns expert weights `(N, 8, 2)` and temporal weights `(N, 8, 4)`:

```text
control -> Linear(6, 9) -> reshape into 3 groups of 3 -> group softmax
        -> Linear(9, 6, bias=False) -> clamp -> log -> support scaling
control -> Linear(6, 6) -> tanh -> residual scaling
                            sum both paths
                split into 2 expert + 4 temporal logits
              expert softmax / softmax over the 8 windows
```

The module has no explicit controller-state selection, Gaussian-kernel calculation or controller-center/scale buffers. The former calibration and state mapping are absorbed into the affine layer. For a state coordinate `s`, centers `c_k` and a shared scale `d`, the identity is:

```text
softmax_k(-(s - c_k)^2 / (2 d^2))
  = softmax_k((c_k / d^2) s - c_k^2 / (2 d^2)).
```

The common squared-input term cancels within each group. Conversion subtracts the middle-center affine logit from all three logits, which also leaves softmax unchanged and reduces coefficient magnitudes. The original scale floor is applied during conversion. The previous state projection is composed into the affine weights, and both residual layers are combined into a single `6 -> 6` layer. Support and residual scales are checkpoint buffers.

The checkpoint parameters are algebraically converted from the previous fitted state, not newly trained. Original modality-to-control relationships remain encoded in those parameters. Log-support, its numerical floor, tanh residuals and normalization retain their previous mathematical roles. Spatial extractors, representation branches, branch aggregation and Anchor mixing are unchanged. This is an inference refactor, not a new training experiment.

CPU verification covered all 60 checkpoints and 1,800 held-out trials. All predicted classes matched v3 and the archived predictions (1,375 correct; 76.39%). The maximum absolute probability difference was `8.65e-7` versus v3 and `1.32e-6` versus the archive (both rounded up). Expert and temporal weights differed by at most `1.79e-7` on these trials. Additional checks on the first checkpoint covered batch sizes 1, 7 and 30, input amplitude factors 0.1, 1 and 10, and random control features. Floating-point operation order changes, so mathematical equivalence does not imply bitwise-identical probabilities or guarantees for arbitrary extreme inputs and other hardware.

## Input and output

Supply an NPZ file containing real-valued `eeg` and `meg` arrays, both shaped **(trials, 64, 1000)**: paired 4-second epochs sampled at **250 Hz**, in the same trial order. These are already preprocessed epochs, before model channel scaling. Do not apply channel scaling a second time. The model performs its saved channel scaling, whole-epoch 8–13 / 18–30 Hz Fourier filtering, linear spatial filtering, and eight-window log-variance extraction internally.

Channels and physical amplitude units must match the checkpoint's original input convention. `load_model(...).channel_names` exposes the required order. The command checks `eeg_channel_names`, `meg_channel_names` and `sampling_frequency_hz` when included in the input file. It does not resample, remove artifacts or infer missing channel mappings.

Output arrays are `probability` (trials × 3) and `prediction` (trials). Class order is **0: left-hand imagery; 1: right-hand imagery; 2: both-feet imagery**. Labels are not required for inference.

## Run

Python 3.10 or later; verified on CPU with PyTorch 2.6 and NumPy 2.2.

```bash
python -m pip install -r requirements.txt
python predict.py --checkpoint weights/sub01/fold_0.pt --input /path/to/epochs.npz --output /path/to/predictions.npz
```

```python
import numpy as np
from predict import predict

with np.load("/path/to/epochs.npz", allow_pickle=False) as data:
    probabilities = predict("weights/sub01/fold_0.pt", data["eeg"], data["meg"])
classes = probabilities.argmax(axis=1)
```

Use the checkpoint corresponding to the participant and held-out block when reproducing archived predictions: `fold_0` through `fold_4` correspond to block indices 0 through 4. These are participant-specific models, not a single model validated on unseen participants. Do not pool predictions from checkpoints that saw a trial during fitting as held-out predictions.

Only inference code and fitted state are distributed here. No recordings, labels, training routines, data-generation routines, optimizer states, training indices, analyses or manuscript files are included.
