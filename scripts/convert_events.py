"""Convert one MVSEC or DSEC sequence into the event store.

    python scripts/convert_events.py mvsec --sequence indoor_flying1
    python scripts/convert_events.py dsec  --sequence thun_00_a

Writes ``<outputs.events>/<dataset>_<sequence>_<cam>.h5`` and a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import yaml

from evflow.io import dsec, mvsec

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=["mvsec", "dsec"])
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--cam", default="left")
    ap.add_argument("--paths", type=Path, default=REPO / "configs/paths.local.yaml")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.paths.read_text())
    out_dir = Path(cfg["outputs"]["events"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{args.dataset}_{args.sequence}_{args.cam}.h5"
    if dst.exists() and not args.overwrite:
        print(f"{dst} exists (use --overwrite)", file=sys.stderr)
        return 1

    t0 = time.time()
    if args.dataset == "mvsec":
        scene = re.sub(r"\d+$", "", args.sequence)
        src = Path(cfg["mvsec"]["root"]) / scene / f"{args.sequence}_data.hdf5"
        summary = mvsec.convert_events(src, dst, sequence=args.sequence, cam=args.cam)
    else:
        seq_dir = Path(cfg["dsec"]["root"]) / args.sequence
        summary = dsec.convert_events(seq_dir, dst, sequence=args.sequence, camera=args.cam)
    wall = time.time() - t0

    manifest = {"dataset": args.dataset, "sequence": args.sequence, "camera": args.cam,
                "summary": summary, "wall_time_s": round(wall, 1)}
    dst.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"store": str(dst), **summary, "wall_time_s": round(wall, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
