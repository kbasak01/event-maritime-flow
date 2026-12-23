"""Singapore Maritime Dataset (on-board videos, 30 fps, 1920x1080) helpers."""

from __future__ import annotations

import subprocess
from os import PathLike
from pathlib import Path


def video_path(onboard_root: str | PathLike, name: str) -> Path:
    stem = Path(name).stem
    return Path(onboard_root) / "Videos" / f"{stem}.avi"


def probe(video: str | PathLike) -> dict:
    """fps (ffprobe ``r_frame_rate``) and frame count (``nb_frames``) of the first video stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,nb_frames,width,height", "-of", "default=nw=1", str(video)],
        capture_output=True, text=True, check=True).stdout
    kv = dict(line.split("=", 1) for line in out.strip().splitlines())
    num, den = kv["r_frame_rate"].split("/")
    return {"fps": float(num) / float(den), "n_frames": int(kv["nb_frames"]),
            "width": int(kv["width"]), "height": int(kv["height"]),
            "r_frame_rate": kv["r_frame_rate"]}


def segment(start_s: float, stop_s: float, fps: float, n_frames: int) -> dict:
    """Frames ``round(start*fps) .. min(round(stop*fps), n_frames - 1)`` of a video."""
    f0 = int(round(start_s * fps))
    f1 = min(int(round(stop_s * fps)), n_frames - 1)
    if f1 <= f0:
        raise ValueError(f"empty segment [{start_s}, {stop_s}] s of a {n_frames}-frame video")
    return {"first_frame": f0, "last_frame": f1, "start_s": f0 / fps, "stop_s": f1 / fps,
            "n_frames": f1 - f0 + 1, "video_s": round((f1 - f0) / fps, 4)}
