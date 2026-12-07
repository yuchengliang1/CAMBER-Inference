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
| Controller | One `64 -> 3` layer shared across bands | `(N, 8, 2, 3)` | Band averaging and controller-state construction |
| Branch marker | One `64 -> 4` layer shared across bands | `(N, 8, 2, 4)` | Branch weighting |
| Route marker | One `64 -> 2` layer shared across bands | `(N, 8, 2, 2)` | Anchor/structured probability mixture |

These modules deliver named features directly to their consumers. Frequency-band selection and window pooling remain explicit. Checkpoint format `camber_inference_v3` stores the dedicated filters and parameterized controller connections; update code and weights together when moving from v1 or v2. Older checkpoint formats are rejected rather than silently using incomplete state.

Equivalence was checked on all 60 checkpoints and 1,800 held-out trials: all predicted classes matched v1 (1,375 correct; 76.39%). The largest absolute class-probability difference from v1 was `1.05e-6` (rounded up), consistent with floating-point operation differences. This is a forward-equivalence check, not a new training experiment.

## Parameterized controller connections

The controller concatenates the band-averaged EEG and MEG features into `(N, 8, 6)`. Three bias-free linear layers replace the explicit coordinate selections and support sums in v2:

| Layer | Mapping | Output |
| --- | --- | --- |
| `controller_state_projection` | `6 -> 3` | Three controller-state coordinates per window |
| `expert_support_projection` | `9 -> 2` | Product and difference supports |
| `temporal_support_projection` | `9 -> 4` | Temporal supports for the four representation branches |

The nine inputs to the support layers are the flattened low/middle/high memberships of the three controller-state coordinates. Gaussian memberships, fitted calibration, log-support terms, bounded residual networks and softmax normalization are retained. Branch aggregation and Anchor mixing are unchanged.

For controller input `[e1, e2, e3, m1, m2, m3]`, the supplied state-projection weights produce `[m1, e2, (e3 + m3)/2]`. The supplied support-projection weights reproduce the previous membership selections and sums. These mappings are stored in each checkpoint instead of expressed as coordinate-index operations in the forward method. They encode the existing design; this conversion does not learn or remove the original modality-to-control assignments. No training is performed, and all weights remain frozen during inference.

The v3 conversion was checked against v2 on all 60 checkpoints and 1,800 held-out trials on CPU: maximum absolute probability difference `0.0`, zero changed predictions, and unchanged accuracy of 1,375/1,800 (76.39%). All three projected intermediate outputs also matched exactly on these trials. Additional checks on the first checkpoint used batch sizes 1, 7 and 30, input amplitude factors 0.1, 1 and 10, and arbitrary finite six-dimensional controller inputs. All original checkpoint tensors were preserved; only the three connection matrices were added. Exact bitwise agreement on other hardware is not implied by these CPU checks.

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
