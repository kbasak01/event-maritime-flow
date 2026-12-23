"""Evaluate a baseline on one test unit.

    python scripts/run_baselines.py --model zero  --dataset mvsec --sequence indoor_flying1 --dt 1
    python scripts/run_baselines.py --model cm    --dataset dsec  --sequence thun_00_a
    python scripts/run_baselines.py --model eraft --dataset mvsec --sequence outdoor_day1 --dt 4

``zero`` is zero flow, ``cm`` contrast maximisation with the parameters of
results/baselines/cm_tune.json, and ``eraft`` the released E-RAFT checkpoints (the 20 Hz MVSEC one
on MVSEC, the DSEC one on DSEC; the latter was trained on DSEC sequences). ``--events v2e`` works
for zero flow on MVSEC. Writes ``results/baselines/<arm>/<unit>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from evflow.eval.datasets import dsec_unit, load_yaml, mvsec_unit
from evflow.eval.run import CMPredictor, ERAFTPredictor, ZeroPredictor, evaluate_windows
from evflow.eval.summary import summarise
from evflow.models.cm_baseline import CMParams
from evflow.models.eraft_runner import WarmStartRunner, load_eraft

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "baselines"
RUNS = REPO / "runs" / "baselines"
CM_TUNE = RESULTS / "cm_tune.json"
MODEL_ID = {"zero": "zero_flow", "cm": "contrast_max", "eraft": "eraft"}


def arm_of(model: str, dataset: str) -> str:
    if model == "eraft":
        return "eraft_mvsec20" if dataset == "mvsec" else "eraft_dsec"
    return {"zero": "zero_flow", "cm": "cm_baseline"}[model]


def frozen_cm_params() -> CMParams:
    if not CM_TUNE.exists():
        raise SystemExit(f"{CM_TUNE} missing: run scripts/tune_cm_baseline.py first")
    return CMParams.from_dict(json.loads(CM_TUNE.read_text())["argmin"]["params"])


def build_unit(args, paths, device):
    ev_cfg = load_yaml("configs/eval_mvsec.yaml")
    er_cfg = load_yaml("configs/eraft.yaml")
    base = load_yaml("configs/evflow.yaml")
    if args.dataset == "mvsec":
        seq_cfg = ev_cfg["sequences"][args.sequence]
        region = ev_cfg["regions"][seq_cfg["region"]]
        windows, data, meta = mvsec_unit(paths, args.sequence, args.dt, split="mvsec_test",
                                         region=region, events=args.events)
        meta.update(region_name=seq_cfg["region"], region=region,
                    mask="valid_gt AND events_in_window (sparse) AND region",
                    gt="EV-FlowNet propagation of *_gt_flow_dist.npz")
    else:
        delta = int(base["windows"]["dsec"]["delta_t_ms"]) * 1000
        windows, data, meta = dsec_unit(paths, args.sequence, delta_t_us=delta)
        meta.update(mask="valid_gt (PNG channel 3), full 640x480 rectified frame",
                    gt="DSEC forward flow PNG")
    extra = {"seed": None, "representation": None, "tags": []}
    if args.model == "zero":
        pred = ZeroPredictor(data.height, data.width)
    elif args.model == "cm":
        params = frozen_cm_params()
        pred = CMPredictor(params, data.height, data.width, device)
        extra.update(seed=0, representation="events (IWE)", params=params.to_dict())
    else:
        arm = arm_of("eraft", args.dataset)
        ck = er_cfg["checkpoints"][arm]
        ck_path = Path(paths["checkpoints"][ck["key"]])
        model = load_eraft(ck_path, sha256=ck["sha256"], num_bins=er_cfg["num_bins"],
                           device=device)
        runner = WarmStartRunner(model, iters=er_cfg["iters"])
        crop = None
        span = None
        if args.dataset == "mvsec":
            r = ev_cfg["regions"][er_cfg["mvsec_input_crop"]]
            crop = (r["rows"][0], r["rows"][1], r["cols"][0], r["cols"][1])
        else:
            span = int(er_cfg["dsec"]["delta_t_ms"]) * 1000
        pred = ERAFTPredictor(runner, data.slicer, bins=er_cfg["num_bins"], height=data.height,
                              width=data.width, device=device, crop=crop, new_span_us=span)
        extra.update(representation=f"voxel{er_cfg['num_bins']} (E-RAFT convention)",
                     tags=(["reference_external", "reference_seen_data"]
                           if args.dataset == "dsec" else ["reference_external"]),
                     params={"iters": er_cfg["iters"], "warm_start": True,
                             "input_crop": crop, "dsec_volume_span_us": span})
    return windows, data, meta, pred, extra, base["metrics"]["bootstrap"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=sorted(MODEL_ID), required=True)
    ap.add_argument("--dataset", choices=["mvsec", "dsec"], required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--dt", type=int, choices=[1, 4])
    ap.add_argument("--events", choices=["real", "v2e"], default="real")
    ap.add_argument("--max-windows", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if (args.dataset == "mvsec") != (args.dt is not None):
        ap.error("--dt is required for mvsec and not allowed for dsec")
    if args.events == "v2e" and (args.dataset != "mvsec" or args.model != "zero"):
        ap.error("--events v2e exists for --model zero on mvsec only")

    arm = arm_of(args.model, args.dataset)
    tag = f"dt{args.dt}" if args.dataset == "mvsec" else "100ms"
    stem = f"{args.dataset}_{args.sequence}_{tag}" + ("_v2e" if args.events == "v2e" else "")
    smoke = args.max_windows is not None
    out_dir = (RUNS / "smoke" / arm) if smoke else (RESULTS / arm)
    out = out_dir / f"{stem}.json"
    if out.exists() and not args.force:
        print(f"skip: {out} exists")
        return 0

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = yaml.safe_load((REPO / "configs/paths.local.yaml").read_text())
    windows, data, meta, pred, extra, boot = build_unit(args, paths, args.device)
    if smoke:
        windows = windows[: args.max_windows]

    t0 = time.time()
    pw = evaluate_windows(windows, data, pred, log=lambda s: print(f"[{stem}] {s}", flush=True))
    wall = time.time() - t0
    summary = summarise(pw, block_seconds=float(boot["block_seconds"]),
                        resamples=int(boot["resamples"]), ci=float(boot["ci"]), seed=0)

    npz_dir = RUNS / ("smoke" if smoke else "npz") / arm
    npz_dir.mkdir(parents=True, exist_ok=True)
    npz = npz_dir / f"{stem}.npz"
    np.savez_compressed(npz, **pw)
    doc = {
        "tier": "T2" if args.events == "v2e" else "T1",
        "arm": arm,
        "model": MODEL_ID[args.model],
        "seed": extra["seed"],
        "dataset": args.dataset,
        "sequence": args.sequence,
        **({"dt": args.dt} if args.dataset == "mvsec" else {"window_ms": 100}),
        "representation": extra["representation"],
        "tags": extra["tags"],
        **summary,
        "protocol": meta,
        **({"params": extra["params"]} if "params" in extra else {}),
        "fwl_protocol": "interpolation=round, t_ref=1 (window end), events in the eval region",
        "per_window_npz": str(npz.relative_to(REPO)),
        "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
        "wall_time_s": round(wall, 1),
        "smoke": smoke,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    m = summary["metrics"]
    print(f"[{stem}] {arm}: EPE {m['epe']} FWL {m['fwl']} n={summary['n_windows']} "
          f"({wall:.0f} s) -> {out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
