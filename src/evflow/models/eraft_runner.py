"""E-RAFT inference with its warm start: the low-resolution flow of the previous sample,
forward-interpolated, initialises the next one.
"""

from __future__ import annotations

import hashlib
from os import PathLike
from pathlib import Path

import torch

from evflow.models.eraft_ref.eraft import ERAFT
from evflow.models.eraft_ref.image_utils import forward_interpolate_pytorch


def build_eraft(num_bins: int = 15) -> ERAFT:
    return ERAFT({"subtype": "warm_start"}, n_first_channels=num_bins)


def load_eraft(checkpoint: str | PathLike, *, sha256: str, num_bins: int = 15,
               device: str | torch.device = "cpu") -> ERAFT:
    # the released file is a full pickle, so check that it is the official one before loading
    got = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if got != sha256:
        raise ValueError(f"{checkpoint}: checksum {got} does not match configs/eraft.yaml")
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    model = build_eraft(num_bins)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


class WarmStartRunner:
    """Runs E-RAFT over a chain of samples; ``reset()`` starts a new chain."""

    def __init__(self, model: ERAFT, *, iters: int = 12) -> None:
        self.model = model
        self.iters = iters
        self.flow_init: torch.Tensor | None = None

    def reset(self) -> None:
        self.flow_init = None

    @torch.no_grad()
    def __call__(self, vox_old: torch.Tensor, vox_new: torch.Tensor) -> torch.Tensor:
        """(B, H, W) voxel grids of the previous and the current window -> flow (2, H, W)."""
        dev = next(self.model.parameters()).device
        flow_low, preds = self.model(vox_old[None].to(dev), vox_new[None].to(dev),
                                     iters=self.iters, flow_init=self.flow_init)
        self.flow_init = forward_interpolate_pytorch(flow_low)
        return preds[-1][0]
