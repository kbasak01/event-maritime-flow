"""LaRS reader: clip frames, semantic masks and scene attributes.

LaRS documents no frame rate, so 30 fps is assumed and flow is reported per frame interval.
"""

from __future__ import annotations

import json
from os import PathLike
from pathlib import Path

import numpy as np

from evflow.io.frames import resize_labels

CLASSES = ("water", "sky", "obstacle")
SEMANTIC_VALUES = {"obstacle": 0, "water": 1, "sky": 2}
ATTRIBUTE_FIELDS = ("scene_type", "lighting", "reflections", "waves")
SPECIAL_FIELDS = ("extra_dark", "extra_bright", "glitter", "dirty_lens", "wakes", "rain", "fog",
                  "plants_debris")
# ordinal attributes (levels in increasing order) for rank correlations
ORDINAL = {"waves": ("still", "moderate", "rough"),
           "reflections": ("none", "moderate", "heavy")}


# ---------------------------------------------------------------------------------------------
# clips and frames

def every_kth(clips: list[dict], n: int) -> list[dict]:
    """Every k-th clip in manifest order, k = len // n, first n."""
    if n <= 0 or n > len(clips):
        raise ValueError(f"cannot take {n} of {len(clips)} clips")
    return clips[:: len(clips) // n][:n]


def clip_frames(root: str | PathLike, subset: str, prefix: str, first: int,
                last: int) -> list[Path]:
    """``images_seq`` files of frames ``first..last`` (inclusive); all must exist."""
    d = Path(root) / subset / "images_seq"
    files = [d / f"{prefix}_{n:05d}.jpg" for n in range(first, last + 1)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"LaRS clip frames missing: {missing[:3]}")
    return files


def keyframe_indices(clip: dict) -> list[int]:
    """Local frame indices (0 = ``clip['first']``) of the clip's keyframes."""
    out = []
    for kf in clip["keyframes"]:
        n = int(kf.rsplit("_", 1)[1])
        if not clip["first"] <= n <= clip["last"]:
            raise ValueError(f"{kf} outside clip {clip['clip']}")
        out.append(n - int(clip["first"]))
    return out


def clip_spec(clip: dict) -> str:
    """Runner argument ``prefix:first:last``."""
    return f"{clip['prefix']}:{int(clip['first'])}:{int(clip['last'])}"


# ---------------------------------------------------------------------------------------------
# annotations

def load_attributes(root: str | PathLike, subset: str) -> dict[str, dict]:
    """Keyframe stem -> flat attributes; ``None`` where the annotation has null."""
    doc = json.loads((Path(root) / subset / "image_annotations.json").read_text())
    out = {}
    for a in doc["annotations"]:
        lab = a["labels"]
        row = {k: lab.get(k) for k in ATTRIBUTE_FIELDS}
        sp = lab.get("special") or {}
        for k in SPECIAL_FIELDS:
            v = sp.get(k)
            row[f"special.{k}"] = None if v is None else bool(v)
        out[Path(a["file_name"]).stem] = row
    return out


def semantic_mask(root: str | PathLike, subset: str, keyframe: str,
                  size: tuple[int, int] | None = None) -> np.ndarray:
    """uint8 label map of a keyframe, optionally resized (nearest) to ``size = (W, H)``."""
    from PIL import Image

    with Image.open(Path(root) / subset / "semantic_masks" / f"{keyframe}.png") as im:
        lab = np.array(im)
    if lab.ndim != 2:
        raise ValueError(f"{keyframe}: semantic mask is not single-channel ({lab.shape})")
    return resize_labels(lab, size) if size is not None else lab


def class_masks(lab: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean map per class; ``ignore`` holds every value outside the mapping."""
    out = {c: lab == v for c, v in SEMANTIC_VALUES.items()}
    known = np.zeros(lab.shape, bool)
    for m in out.values():
        known |= m
    out["ignore"] = ~known
    return {c: out[c] for c in (*CLASSES, "ignore")}
