"""RAFT teacher for the maritime events.

torchvision ``raft_large`` runs forward and backward on consecutive source frames, resized as v2e
resizes them. A pixel x is consistent when x + f(x) lies inside the image and

    |f(x) + b(x + f(x))|^2 < alpha1 (|f(x)|^2 + |b(x + f(x))|^2) + alpha2

with ``b`` sampled bilinearly. The teacher is a frame-based estimate, not ground truth.
"""

from __future__ import annotations

import numpy as np

WEIGHTS = "C_T_SKHT_V2"
ITERS = 12            # torchvision default


def fb_consistency_mask(f, b, alpha1: float, alpha2: float):
    """Consistent pixels (N, H, W) of forward and backward flows ``f``, ``b`` (N, 2, H, W)."""
    import torch
    import torch.nn.functional as F

    n, _, h, w = f.shape
    ys, xs = torch.meshgrid(torch.arange(h, dtype=f.dtype, device=f.device),
                            torch.arange(w, dtype=f.dtype, device=f.device), indexing="ij")
    xt, yt = xs + f[:, 0], ys + f[:, 1]
    inside = (xt >= 0) & (xt <= w - 1) & (yt >= 0) & (yt <= h - 1)
    gx = 2 * xt.clamp(0, w - 1) / max(w - 1, 1) - 1
    gy = 2 * yt.clamp(0, h - 1) / max(h - 1, 1) - 1
    bw = F.grid_sample(b, torch.stack([gx, gy], dim=-1), mode="bilinear",
                       padding_mode="border", align_corners=True)
    lhs = ((f + bw) ** 2).sum(1)
    rhs = alpha1 * ((f ** 2).sum(1) + (bw ** 2).sum(1)) + alpha2
    return inside & (lhs < rhs)


def pad_to_multiple(x, k: int = 8):
    """Replicate-pad (N, C, H, W) on the bottom/right to multiples of ``k``; returns (x, (h, w))."""
    import torch.nn.functional as F

    h, w = x.shape[-2:]
    ph, pw = (-h) % k, (-w) % k
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    return x, (h, w)


class RaftTeacher:
    """torchvision RAFT on uint8 RGB frames (H, W, 3); ``model`` replaces the network."""

    def __init__(self, device: str = "cuda", weights: str = WEIGHTS, iters: int = ITERS,
                 model=None):
        import torch

        self.device = torch.device(device)
        self.iters = int(iters)
        self.weights = weights
        if model is None:
            from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

            w = getattr(Raft_Large_Weights, weights)
            model = raft_large(weights=w, progress=False)
            self.weights_url = w.url
        else:
            self.weights_url = None
        self.model = model.eval().to(self.device)

    @staticmethod
    def _prep(frames: list[np.ndarray], device):
        import torch

        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
        return (x / 255.0 * 2.0 - 1.0).to(device)

    def __call__(self, img1: list[np.ndarray], img2: list[np.ndarray]) -> np.ndarray:
        """Forward flow img1 → img2 for a batch, (N, 2, H, W) float32."""
        import torch

        a, (h, w) = pad_to_multiple(self._prep(img1, self.device))
        b, _ = pad_to_multiple(self._prep(img2, self.device))
        with torch.inference_mode():
            flow = self.model(a, b, num_flow_updates=self.iters)[-1]
        return flow[:, :, :h, :w].float().cpu().numpy()

    def pairs(self, frames: list[np.ndarray], alpha1: float, alpha2: float,
              batch: int = 4) -> dict:
        """Forward flow (n-1, 2, H, W) and consistency mask (n-1, H, W) of consecutive frames."""
        import torch

        fw, ok = [], []
        for s in range(0, len(frames) - 1, batch):
            e = min(s + batch, len(frames) - 1)
            a, b = frames[s:e], frames[s + 1:e + 1]
            f = self(a, b)
            r = self(b, a)
            ft, rt = torch.from_numpy(f), torch.from_numpy(r)
            ok.append(fb_consistency_mask(ft.double(), rt.double(), alpha1, alpha2).numpy())
            fw.append(f)
        return {"flow": np.concatenate(fw), "valid": np.concatenate(ok)}
