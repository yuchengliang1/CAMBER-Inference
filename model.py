"""CAMBER forward classifier. All fitted state is loaded from one checkpoint."""

from pathlib import Path

import torch
from torch import nn

EPS = 1e-8
KAPPA_ALPHA = 1.75
KAPPA_G = 2.25
KAPPA_LAMBDA = 2.25
DELTA_W = 0.15
DELTA = 0.12
EPSILON_LAMBDA = 0.02


class SpatialFilters(nn.Module):
    """Separate 64-to-24 linear spatial filters for EEG and MEG."""

    def __init__(self):
        super().__init__()
        self.filters = nn.ModuleList([nn.Linear(64, 24, bias=False) for _ in range(2)])
        self.register_buffer("band_fft_masks", torch.empty(2, 501))

    def forward(self, signal, modality):
        spectrum = torch.fft.rfft(signal, dim=-1)
        band_signal = torch.fft.irfft(
            spectrum.unsqueeze(1) * self.band_fft_masks.view(1, 2, 1, -1),
            n=1000, dim=-1,
        )
        projected = self.filters[modality](band_signal.transpose(-1, -2)).transpose(-1, -2)
        windows = projected.reshape(len(signal), 2, 24, 8, 125)
        # batch, window, band, spatial coordinate
        return windows.var(dim=-1, unbiased=False).clamp_min(1e-6).log().permute(0, 3, 1, 2)


class _Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 12), nn.Tanh(), nn.Identity(), nn.Linear(12, 3))

    def forward(self, value):
        return self.net(value)


class _Anchor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 3))

    def forward(self, value):
        return self.net(value)


def _encoder(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.Tanh())


class CAMBER(nn.Module):
    """Accept paired float32 (N, 64, 1000) epochs; return (N, 3) probabilities.

    Use load_model() to load every weight, channel scale and calibration buffer.
    The input has already undergone acquisition-specific preprocessing.
    """

    def __init__(self):
        super().__init__()
        self.coordinates = SpatialFilters()
        self.eeg_direct_encoder = _encoder(4, 16)
        self.meg_direct_encoder = _encoder(4, 16)
        self.eeg_pair_encoder = _encoder(4, 8)
        self.meg_pair_encoder = _encoder(4, 8)
        self.product_expert = _encoder(8, 8)
        self.difference_expert = _encoder(8, 8)
        self.pair_projection = _encoder(16, 16)
        self.expert_selector_residual = nn.Linear(3, 2)
        self.path_eeg_to_meg = _encoder(8, 16)
        self.path_meg_to_eeg = _encoder(8, 16)
        self.fusion_projection = _encoder(32, 16)
        self.temporal_controller_residual = nn.Linear(3, 4)
        self.branch_marker_residual = nn.Linear(4, 4)
        self.eeg_head = _Head()
        self.meg_head = _Head()
        self.pair_head = _Head()
        self.fusion_head = _Head()
        self.anchor = _Anchor()
        self.anchor_mix_residual = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        self.register_buffer("eeg_scale", torch.ones(64))
        self.register_buffer("meg_scale", torch.ones(64))
        self.register_buffer("controller_centers", torch.zeros(3, 3))
        self.register_buffer("controller_scales", torch.ones(3))
        self.register_buffer("anchor_route_center", torch.tensor(0.0))
        self.register_buffer("anchor_route_scale", torch.tensor(1.0))
        self._loaded = False

    @staticmethod
    def _features(power, low, high):
        return torch.cat((power[:, :, 0, low], power[:, :, 1, high]), dim=-1)

    @staticmethod
    def _pair(source, target):
        return torch.cat((source, target, source * target, (source - target).abs()), dim=-1)

    @torch.inference_mode()
    def forward(self, eeg, meg):
        if not self._loaded:
            raise RuntimeError("Load a checkpoint with load_model() before classification.")
        for name, signal in (("eeg", eeg), ("meg", meg)):
            if signal.ndim != 3 or tuple(signal.shape[1:]) != (64, 1000):
                raise ValueError(f"{name} must have shape (N, 64, 1000).")
            if signal.dtype != torch.float32 or signal.device != self.eeg_scale.device:
                raise ValueError(f"{name} must be float32 on {self.eeg_scale.device}.")
            if not torch.isfinite(signal).all():
                raise ValueError(f"{name} contains NaN or infinite values.")
        if eeg.shape[0] != meg.shape[0]:
            raise ValueError("EEG and MEG must have the same number of paired trials.")
        if eeg.shape[0] == 0:
            return eeg.new_empty((0, 3))

        e = self.coordinates(eeg / self.eeg_scale[None, :, None], 0)
        m = self.coordinates(meg / self.meg_scale[None, :, None], 1)
        ec, mc = e[:, :, :, 15:18].mean(2), m[:, :, :, 15:18].mean(2)
        state = torch.stack((mc[..., 0], ec[..., 1], .5 * (ec[..., 2] + mc[..., 2])), -1)
        centers = self.controller_centers.view(1, 1, 3, 3)
        scales = self.controller_scales.view(1, 1, 3, 1).clamp_min(.04)
        membership = torch.softmax(-.5 * ((state.unsqueeze(-1) - centers) / scales).square(), -1)

        expert_logits = torch.stack((membership[..., 0, 2], membership[..., 0, 0]), -1)
        expert_weights = torch.softmax(
            expert_logits.clamp_min(EPS).log()
            + DELTA_W * torch.tanh(self.expert_selector_residual(state)), -1,
        )
        a = self.eeg_pair_encoder(self._features(e, [4, 6], [5, 7]))
        b = self.meg_pair_encoder(self._features(m, [4, 6], [5, 7]))
        paired = self.pair_projection(torch.cat((
            self.product_expert(a * b) * expert_weights[..., :1],
            self.difference_expert((a - b).abs()) * expert_weights[..., 1:],
        ), -1))
        e2m = self.path_eeg_to_meg(self._pair(
            self._features(e, [8], [9]), self._features(m, [8], [9]),
        ))
        m2e = self.path_meg_to_eeg(self._pair(
            self._features(m, [10], [11]), self._features(e, [10], [11]),
        ))
        tokens = (
            self.eeg_direct_encoder(self._features(e, [0, 1], [2, 3])),
            self.meg_direct_encoder(self._features(m, [0, 1], [2, 3])),
            paired, self.fusion_projection(torch.cat((e2m, m2e), -1)),
        )
        support = torch.stack((membership[..., 1, 0], membership[..., 1, 2],
                               membership[..., 0, 0] + membership[..., 0, 2],
                               membership[..., 2, 0] + membership[..., 2, 2]), -1)
        temporal_logits = (KAPPA_ALPHA * support.clamp_min(EPS).log()
                           + DELTA * torch.tanh(self.temporal_controller_residual(state)))
        # Retain the archived arithmetic order (weights * 8, followed by / 8).
        temporal_weights = torch.softmax(temporal_logits.transpose(1, 2), -1).transpose(1, 2) * 8.
        summaries = [(token * temporal_weights[..., r, None]).sum(1) / 8.
                     for r, token in enumerate(tokens)]
        heads = (self.eeg_head, self.meg_head, self.pair_head, self.fusion_head)
        logits = torch.stack([head(summary) for head, summary in zip(heads, summaries)], 1)
        marker = (.5 * (e[:, :, :, 18:22].mean(2) + m[:, :, :, 18:22].mean(2))).mean(1)
        zmarker = (marker - marker.mean(-1, keepdim=True)) / marker.var(-1, unbiased=False, keepdim=True).add(EPS).sqrt()
        branch_weights = torch.softmax(
            KAPPA_G * zmarker + DELTA * torch.tanh(self.branch_marker_residual(marker)), -1,
        )
        structured = torch.softmax((branch_weights.unsqueeze(-1) * logits).sum(1), -1)
        anchor_features = torch.cat((e[:, :, :, 12:15].flatten(-2).mean(1),
                                     m[:, :, :, 12:15].flatten(-2).mean(1)), -1)
        anchor = torch.softmax(self.anchor(anchor_features), -1)
        route = .5 * (e[:, :, :, 22:24].mean(2) + m[:, :, :, 22:24].mean(2))
        cue = route[..., 1].mean(1) - route[..., 0].mean(1)
        cue = (cue - self.anchor_route_center) / self.anchor_route_scale.clamp_min(.04)
        initial = (EPSILON_LAMBDA + (1 - 2 * EPSILON_LAMBDA) * torch.sigmoid(KAPPA_LAMBDA * cue)).unsqueeze(-1)
        mixing = (initial + DELTA * torch.tanh(self.anchor_mix_residual(route.mean(1)))).clamp(
            EPSILON_LAMBDA, 1 - EPSILON_LAMBDA,
        )
        probability = mixing * structured + (1 - mixing) * anchor
        return probability.clamp_min(EPS).log().exp()


def load_model(checkpoint: str | Path, device="cpu") -> CAMBER:
    """Load the inference-only checkpoint without arbitrary pickle execution."""
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if bundle.get("format") != "camber_inference_v1":
        raise ValueError("Expected a CAMBER-Inference checkpoint.")
    model = CAMBER()
    model.load_state_dict(bundle["state_dict"], strict=True)
    for key, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor: {key}")
    if (model.eeg_scale <= 0).any() or (model.meg_scale <= 0).any():
        raise ValueError("Channel scales must be positive.")
    model.channel_names = bundle["channel_names"]
    model._loaded = True
    return model.to(device).requires_grad_(False).eval()
