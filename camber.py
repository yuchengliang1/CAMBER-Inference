"""CAMBER | inference on paired 250 Hz EEG and MEG."""

import torch
from torch import nn
from torch.nn import functional as F


class CAMBER(nn.Module):
    """Four branches and an Anchor route. All fitted tensors travel with the module."""

    def __init__(self, bundle, method="CAMBER"):
        super().__init__()
        self.method = method
        self.fixed_lambda = bundle["fixed_lambda"]
        self.kappa = float(bundle["kappa"])
        self.channels = bundle["channels"]
        self.participant = bundle["participant"]
        self.fold = bundle["fold"]
        self.register_buffer("rms", bundle["rms"])
        if method not in bundle["models"]:
            raise ValueError(f"Unknown model {method!r}. Choose from {list(bundle['models'])}")
        for key, tensor in bundle["models"][method].items():
            self.register_buffer(key.replace(".", "__"), tensor)

    @property
    def fitted_count(self):
        return sum(
            value.numel()
            for name, value in self.named_buffers()
            if name.endswith(("__weight", "__bias")) or name.startswith("static_")
        )

    def tensor(self, key):
        return getattr(self, key.replace(".", "__"))

    def linear(self, name, x):
        return F.linear(x, self.tensor(name + ".weight"), self.tensor(name + ".bias"))

    def encode(self, name, x):
        return self.linear(name + ".0", x).tanh()

    def features(self, x, m):
        """Band-specific projections followed by log variance in eight 125-sample windows."""
        if x.ndim != 3 or not len(x) or x.shape[1:] != (64, 1000) or not torch.isfinite(x).all():
            raise ValueError("Expected finite (N,64,1000) epochs.")
        x = x.float() / self.rms[m][None, :, None]
        masks = self.tensor("coordinates.band_fft_masks")
        bands = torch.fft.irfft(torch.fft.rfft(x)[:, None] * masks[None, :, None], n=1000)

        def extract(w):
            y = torch.einsum("nbct,bkc->nbkt", bands, F.normalize(w, dim=-1, eps=1e-8))
            v = y.reshape(len(x), 2, -1, 8, 125).var(-1, unbiased=False)
            return v.clamp_min(1e-6).log().permute(0, 3, 1, 2).flatten(2)

        f = dict(
            direct=extract(self.tensor("coordinates.direct_task")[m]),
            pair=extract(self.tensor("coordinates.pair_task")[m].transpose(0, 1)),
        )
        for direction in range(2):
            endpoint = m if direction == 0 else 1 - m
            f[direction] = extract(
                self.tensor("coordinates.path_task")[direction, endpoint][:, None]
            )
        for name in ("anchor_task", "controller", "branch", "anchor_route"):
            feat = extract(self.tensor("coordinates." + name)[m][None].expand(2, -1, -1))
            f[name] = feat if name == "anchor_task" else feat.reshape(len(x), 8, 2, -1).mean(2)
        return f

    @torch.no_grad()
    def forward(self, eeg, meg, details=False):
        if eeg.shape != meg.shape:
            raise ValueError("EEG and MEG must match.")
        e, m = self.features(eeg, 0), self.features(meg, 1)
        return self.decode(e, m, details=details)

    def decode(self, e, m, details=False, align=None):
        """Combine encoded windows. align reorders paired gates for the realignment control."""
        mode = self.method
        if mode in ("eeg_only", "meg_only"):
            x = (e if mode == "eeg_only" else m)["direct"].mean(1)
            p = self.linear("classifier.2", self.encode("classifier", x)).softmax(1)
            return {"prob": p} if details else p
        k = self.kappa
        # Calibrated memberships control product/difference and temporal pooling.
        E, M = e["controller"], m["controller"]
        s = torch.stack((M[..., 0], E[..., 1], (E[..., 2] + M[..., 2]) * 0.5), -1)
        z = (s[..., None] - self.controller_centers) / self.controller_scales[:, None].clamp_min(
            0.04
        )
        u = (-0.5 * z.square()).softmax(-1)
        w = u[..., 0, [2, 0]].clamp_min(1e-8).log().softmax(-1)
        support = torch.stack(
            (u[..., 1, 0], u[..., 1, 2], u[..., 0, 0] + u[..., 0, 2], u[..., 2, 0] + u[..., 2, 2]),
            -1,
        )
        alpha = (k * support.clamp_min(1e-8).log()).transpose(1, 2).softmax(-1).transpose(1, 2)
        if mode in ("uniform_temporal", "no_bidirectional_path_controller"):
            alpha = torch.ones_like(alpha) / 8
        if mode == "no_bidirectional_path_controller":
            w = torch.ones_like(w) / 2
        if mode in ("static_temporal", "static_both"):
            alpha = self.static_temporal_logits[None].expand(len(e["direct"]), -1, -1).softmax(1)
        if align is not None:
            w = w.gather(1, align[..., None].expand_as(w))
            alpha = alpha.clone()
            alpha[..., 2] = alpha[..., 2].gather(1, align)

        # Paired interactions and the two directional fusion paths.
        a, b = self.encode("eeg_pair_encoder", e["pair"]), self.encode(
            "meg_pair_encoder", m["pair"]
        )
        x1, x2 = (a, b) if mode == "matched_concat" else (a * b, (a - b).abs())
        pair = torch.cat(
            (
                self.encode("product_expert", x1) * w[..., :1],
                self.encode("difference_expert", x2) * w[..., 1:],
            ),
            -1,
        )

        def path(name, x, y):
            return self.encode(name, torch.cat((x, y, x * y, (x - y).abs()), -1))

        both = torch.cat(
            (path("path_eeg_to_meg", e[0], m[0]), path("path_meg_to_eeg", m[1], e[1])), -1
        )
        if mode == "no_bidirectional_path_controller":
            both = torch.zeros_like(both)
        tokens = [
            self.encode("eeg_direct_encoder", e["direct"]),
            self.encode("meg_direct_encoder", m["direct"]),
            self.encode("pair_projection", pair),
            self.encode("fusion_projection", both),
        ]
        logits = []
        for r, name in enumerate(("eeg", "meg", "pair", "fusion")):
            h = (tokens[r] * (8 * alpha[..., r, None])).mean(1)
            head = name + "_head.net"
            logits.append(self.linear(head + ".3", self.encode(head, h)))

        # Combine four branch logits, then mix class probabilities with the Anchor.
        v = ((e["branch"] + m["branch"]) * 0.5).mean(1)
        v = (v - v.mean(-1, keepdim=True)) / (
            v.var(-1, unbiased=False, keepdim=True) + 1e-8
        ).sqrt()
        g = (k * v).softmax(-1)
        if mode == "fixed_branch_gate":
            g = torch.ones_like(g) / 4
        if mode in ("static_branch", "static_both"):
            g = self.static_branch_logits[None].expand(len(e["direct"]), -1).softmax(-1)
        ps = (g[..., None] * torch.stack(logits, 1)).sum(1).softmax(-1)
        pooled = torch.cat((e["anchor_task"].mean(1), m["anchor_task"].mean(1)), -1)
        pa = self.linear("anchor.net.2", self.encode("anchor.net", pooled)).softmax(-1)
        marker = (e["anchor_route"] + m["anchor_route"]) * 0.5
        cue = marker[..., 1].mean(1) - marker[..., 0].mean(1)
        lam = (
            k * ((cue - self.anchor_route_center) / self.anchor_route_scale.clamp_min(0.04))
        ).sigmoid()[:, None]
        if mode == "fixed_anchor_mixing":
            lam = torch.full_like(lam, self.fixed_lambda)
        if mode == "no_anchor":
            lam = torch.ones_like(lam)
        p = (lam * ps + (1 - lam) * pa).clamp_min(1e-8).log().exp()
        if details:
            return dict(prob=p, structured=ps, anchor=pa, alpha=alpha, g=g, expert=w, mixing=lam)
        return p


def load_model(path, method="CAMBER"):
    """Load one independent fold. The returned module can be moved with .to(device)."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("format") != "CAMBER-v1":
        raise ValueError("Expected a CAMBER-v1 weight bundle.")
    return CAMBER(bundle, method).eval()
