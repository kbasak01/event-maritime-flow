"""Frame geometry and clock of the maritime sequences.

v2e resizes every frame with INTER_AREA to the output size without keeping the aspect ratio.
Teacher frames and class masks use the same resize, so they share the event pixel grid.
Frame k is at ``k / fps`` seconds on v2e's clock.
"""

from __future__ import annotations

import numpy as np


def resize_like_v2e(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``size = (width, height)``; INTER_AREA, as v2e does (no-op when already that size)."""
    import cv2

    w, h = size
    if img.shape[1] == w and img.shape[0] == h:
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def resize_labels(lab: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a label map to ``size = (width, height)``."""
    import cv2

    w, h = size
    if lab.shape[1] == w and lab.shape[0] == h:
        return lab
    return cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)


def scale_factors(native: tuple[int, int], size: tuple[int, int]) -> tuple[float, float]:
    """Output px per native px along x and y (equal only for an aspect-preserving resize)."""
    return size[0] / native[0], size[1] / native[1]


def native_size(path) -> tuple[int, int]:
    """(width, height) of an image file without decoding the pixels."""
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def frame_times_us(n_frames: int, fps: float, t_offset_us: int = 0) -> np.ndarray:
    """Absolute integer µs of source frames 0..n-1 on v2e's uniform clock."""
    return int(t_offset_us) + np.round(np.arange(n_frames, dtype=np.float64)
                                       * (1e6 / fps)).astype(np.int64)
