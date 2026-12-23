"""Compute RAFT teacher flow for the maritime corpus.

    python scripts/run_teacher.py [--corpus smd_test] [--limit 1]

Reads the frames v2e was fed, resizes them as v2e does, and writes
``<outputs.events>/teacher/<corpus>/<unit>.h5``. Existing files are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from evflow.io import lars as lars_io
from evflow.io.frames import resize_like_v2e
from evflow.sim import maritime_corpus as mc
from evflow.teacher import raft
from evflow.teacher.cache import write

REPO = Path(__file__).resolve().parents[1]
CORPORA = ("smd_train", "smd_test", "lars_train", "lars_eval_ct100")


def teacher_root(paths: dict) -> Path:
    return Path(paths["outputs"]["events"]) / "teacher"


def teacher_path(paths: dict, unit: dict) -> Path:
    return teacher_root(paths) / unit["corpus"] / f"{unit['name']}.h5"


def unit_frames(paths: dict, unit: dict) -> list[Path]:
    root = mc.out_root(paths)
    if unit["source"] == "smd":
        f0, f1 = unit["frames"]
        d = root / "frames_cache" / f"smd_{Path(unit['video']).stem}_{f0:06d}_{f1:06d}" / "frames"
        files = sorted(d.glob("*.png"))
    else:
        prefix, first, last = unit["clip"].rsplit(":", 2)
        files = lars_io.clip_frames(paths["lars"]["root"], unit["subset"], prefix, int(first),
                                    int(last))
    if len(files) != unit["n_frames"]:
        raise RuntimeError(f"{unit['key']}: {len(files)} frames, plan says {unit['n_frames']}")
    return files


def unit_manifest(paths: dict, unit: dict) -> dict:
    return json.loads((mc.out_root(paths) / unit["corpus"] / f"{unit['name']}.json").read_text())


def run_unit(paths: dict, unit: dict, teacher: raft.RaftTeacher, cfg_t: dict) -> dict:
    import cv2

    out = teacher_path(paths, unit)
    if out.exists():
        return {"key": unit["key"], "skipped": True}
    files = unit_frames(paths, unit)
    man = unit_manifest(paths, unit)
    w, h = man["conversion"]["width"], man["conversion"]["height"]
    frames = [cv2.cvtColor(resize_like_v2e(cv2.imread(str(f), cv2.IMREAD_COLOR), (w, h)),
                           cv2.COLOR_BGR2RGB) for f in files]
    t0 = time.time()
    res = teacher.pairs(frames, cfg_t["alpha1"], cfg_t["alpha2"])
    wall = time.time() - t0
    write(out, res, {
        "unit": unit["key"], "model": "torchvision raft_large", "weights": teacher.weights,
        "iterations": teacher.iters, "alpha1": cfg_t["alpha1"], "alpha2": cfg_t["alpha2"],
        "flow_units": "px per frame interval, forward, frames k -> k+1"})
    return {"key": unit["key"], "n_windows": len(res["flow"]), "wall_time_s": round(wall, 2),
            "coverage": float(res["valid"].mean())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", action="append", choices=CORPORA)
    ap.add_argument("--limit", type=int, default=None, help="units per corpus")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    paths = yaml.safe_load((REPO / "configs" / "paths.local.yaml").read_text())
    cfg_t = yaml.safe_load((REPO / "configs" / "evflow.yaml").read_text())["metrics"][
        "teacher"]["fb_consistency"]
    plan = mc.load_plan(paths)
    teacher = raft.RaftTeacher(device=a.device)
    for c in a.corpus or CORPORA:
        for u in [u for u in plan["units"] if u["corpus"] == c][: a.limit]:
            print(json.dumps(run_unit(paths, u, teacher, cfg_t)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
