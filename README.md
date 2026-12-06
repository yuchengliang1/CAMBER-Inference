# CAMBER-Inference

Minimal forward-classification implementation of CAMBER for paired EEG and MEG.

- `model.py`: spatial filters, representation branches, aggregation and prediction mixture.
- `predict.py`: load a checkpoint and classify supplied epochs.
- `weights/sub01` through `weights/sub12`: five participant-specific checkpoints each (`fold_0.pt` through `fold_4.pt`).

Each checkpoint contains all weights, channel scales, calibration buffers and expected channel names. No separate projection dictionary or calibration file is required. The spatial filters are two ordinary linear layers, each mapping 64 channels to 24 components. Their supplied weights were transferred from the archived main configuration, not newly learned by this export. All parameters are frozen at inference.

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
