"""Calibrate v2e's contrast threshold on the tune slice.

Each grid cell (contrast threshold, sigma, lowpass cutoff, shot noise) converts three 4 s segments
of ``mvsec_tune``. The objective is the mean normalised Wasserstein distance between the statistics
of v2e and real events (``sim/stats.py``). Cells whose events lag the real ones by more than
``lag_rule.max_abs_peak_lag_frames`` are excluded, and the best remaining cell is chosen. The
randomisation range spans the eligible cells within ``rand_rule.factor`` of the best objective.

    python -m evflow.sim.calibrate real --work DIR0
    python -m evflow.sim.calibrate cell --cell c07 --work DIR0
    python -m evflow.sim.calibrate real --grid calibration_grid_timing --work DIR
    python -m evflow.sim.calibrate cell --grid calibration_grid_timing --cell t10 --work DIR
    python -m evflow.sim.calibrate summarise-timing --work DIR --base-work DIR0

The last command writes results/v2e_calibration_timing.json; the chosen values are the
``mvsec_cal`` and ``mvsec_rand`` profiles in configs/v2e_profiles.yaml.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from evflow.io.mvsec import read_aps_timestamps_us
from evflow.io.store import EventSlicer, EventStore
from evflow.sim import fidelity as F
from evflow.sim import stats as S
from evflow.sim.splits import LeakageError

REPO = Path(__file__).resolve().parents[3]
TUNE_SPLIT = REPO / "splits" / "mvsec_tune.json"
PROFILES = REPO / "configs" / "v2e_profiles.yaml"
PATHS = REPO / "configs" / "paths.local.yaml"
RESULT_TIMING = REPO / "results" / "v2e_calibration_timing.json"
GRID_FLAGS = {"pos_neg_thres": ("--pos_thres", "--neg_thres"), "sigma_thres": ("--sigma_thres",),
              "cutoff_hz": ("--cutoff_hz",), "shot_noise_rate_hz": ("--shot_noise_rate_hz",)}


# ---------------------------------------------------------------------------------------------
# rules

def grid_cells(grid: dict) -> list[dict]:
    """Cells in a fixed order, the threshold varying slowest; ids ``<cell_prefix><i:02d>``."""
    keys = list(GRID_FLAGS)
    prefix = grid.get("cell_prefix", "c")
    cells = []
    for i, vals in enumerate(itertools.product(*(grid[k] for k in keys))):
        cells.append({"cell": f"{prefix}{i:02d}", **{k: float(v) for k, v in zip(
            keys, vals, strict=True)}})
    return cells


def resolve_grid(prof: dict, key: str) -> dict:
    """A grid section; ``base:`` inherits every key the grid does not set."""
    g = dict(prof[key])
    if "base" in g:
        g = {**resolve_grid(prof, g.pop("base")), **g}
    return g


def lag_eligible(lag: dict, max_abs: float) -> bool:
    return abs(float(lag["peak_lag_frames"])) <= max_abs


def cell_overrides(cell: dict) -> dict[str, str]:
    out = {}
    for k, flags in GRID_FLAGS.items():
        for f in flags:
            out[f] = repr(float(cell[k]))
    return out


def tune_aps_range(tune: dict) -> tuple[int, int, int, int]:
    """(aps_first, aps_last, t_start_us, t_end_us) of the single tune range."""
    if tune.get("split") != "mvsec_tune" or len(tune["ranges_us"]) != 1:
        raise LeakageError("calibration needs splits/mvsec_tune.json with one range")
    a = tune["aps"][0]
    t0, t1 = tune["ranges_us"][0]
    return int(a["aps_first"]), int(a["aps_last"]), int(t0), int(t1)


def segments(tune: dict, n: int, n_frames: int) -> list[tuple[int, int]]:
    """``n`` segments of ``n_frames`` APS frames, starts evenly spaced over the tune range."""
    f0, f1, _, _ = tune_aps_range(tune)
    span = f1 - f0 + 1
    if n * n_frames > span:
        raise ValueError("segments do not fit in the tune slice")
    starts = np.linspace(f0, f1 - n_frames + 1, n).round().astype(int)
    segs = [(int(s), int(s) + n_frames - 1) for s in starts]
    check_inside_tune(tune, segs)
    return segs


def check_inside_tune(tune: dict, segs: list[tuple[int, int]]) -> None:
    f0, f1, _, _ = tune_aps_range(tune)
    for a, b in segs:
        if not (f0 <= a <= b <= f1):
            raise LeakageError(f"APS range [{a}, {b}] is outside mvsec_tune [{f0}, {f1}]")


def check_windows_inside_tune(tune: dict, wins: np.ndarray) -> None:
    _, _, t0, t1 = tune_aps_range(tune)
    if wins.size and (wins[:, 0].min() < t0 or wins[:, 1].max() > t1):
        raise LeakageError("a statistics window lies outside mvsec_tune")


def stat_windows(aps_us: np.ndarray, seg: tuple[int, int], warmup: int,
                 block_us: int) -> tuple[np.ndarray, np.ndarray]:
    """APS dt=1 windows of a segment after ``warmup`` frames, and fixed blocks over the same
    span (last partial block dropped)."""
    a, b = seg
    k = np.arange(a + warmup, b)
    wins = np.stack([aps_us[k], aps_us[k + 1]], 1)
    t0, t1 = int(wins[0, 0]), int(wins[-1, 1])
    starts = np.arange(t0, t1 - block_us + 1, block_us, dtype=np.int64)
    return wins, np.stack([starts, starts + block_us], 1)


def rand_range(cells: list[dict], objectives: dict[str, float], argmin: str, factor: float,
               min_halfwidth: float) -> dict:
    """Threshold and sigma ranges of the near-optimal cells, at least +-min_halfwidth wide."""
    best = objectives[argmin]
    near = [c for c in cells if objectives[c["cell"]] <= factor * best]
    am = next(c for c in cells if c["cell"] == argmin)
    out = {"near_cells": [c["cell"] for c in near], "factor": factor,
           "min_halfwidth": min_halfwidth}
    for key, name in (("pos_neg_thres", "thres_range"), ("sigma_thres", "sigma_range")):
        lo = min(c[key] for c in near)
        hi = max(c[key] for c in near)
        out[f"{name}_near"] = [lo, hi]
        out[name] = [round(min(lo, am[key] * (1 - min_halfwidth)), 6),
                     round(max(hi, am[key] * (1 + min_halfwidth)), 6)]
    return out


# ---------------------------------------------------------------------------------------------
# I/O helpers

def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) if path.suffix in (".yaml", ".yml") else json.loads(
        path.read_text())


def _ctx(grid_key: str = "calibration_grid") -> dict:
    prof = _load(PROFILES)
    grid = resolve_grid(prof, grid_key)
    tune = json.loads(TUNE_SPLIT.read_text())
    paths = _load(PATHS)
    segs = segments(tune, int(grid["segments"]["n"]), int(grid["segments"]["n_frames"]))
    return {"prof": prof, "grid": grid, "tune": tune, "paths": paths, "segs": segs}


def _aps_us(paths: dict) -> np.ndarray:
    return read_aps_timestamps_us(Path(paths["mvsec"]["root"]) / "outdoor_day" /
                                  "outdoor_day2_data.hdf5")


def _store_events(path: Path) -> dict:
    with EventStore(path) as s:
        return {"t": s.events["t"][:] + s.t_offset, "x": s.events["x"][:],
                "y": s.events["y"][:], "p": s.events["p"][:]}


def _segment_stats(events_per_seg: list[dict], aps: np.ndarray, ctx: dict) -> dict:
    """Stats pooled over segments: histograms add up; windows per segment."""
    g = ctx["grid"]
    hist = {k: np.zeros(len(S.EDGES[k]) - 1, np.int64) for k in S.STATS}
    n_ev = 0
    for e, seg in zip(events_per_seg, ctx["segs"], strict=True):
        wins, blocks = stat_windows(aps, seg, int(g["warmup_frames"]), int(g["block_ms"]) * 1000)
        check_windows_inside_tune(ctx["tune"], wins)
        st = S.slice_stats(e, wins, blocks, 346, 260)
        for k in S.STATS:
            hist[k] += st["hist"][k]
        n_ev += st["n_events"]
    return {"hist": {k: v.tolist() for k, v in hist.items()}, "n_events": n_ev}


def _real_segment_events(ctx: dict, aps: np.ndarray) -> list[dict]:
    store = Path(ctx["paths"]["outputs"]["events"]) / "mvsec_outdoor_day2_left.h5"
    out = []
    with EventSlicer(store) as sl:
        for a, b in ctx["segs"]:
            e = sl.get_events(int(aps[a]), int(aps[b]))
            if e is None:
                raise RuntimeError(f"real store does not cover APS {a}..{b}")
            out.append(e)
    return out


def _unit_name(cell: str, j: int) -> str:
    return f"{cell}_seg{j}"


# ---------------------------------------------------------------------------------------------
# commands

def cmd_cell(cell_id: str, work: Path, seed: int,
             grid_key: str = "calibration_grid") -> dict:
    ctx = _ctx(grid_key)
    cells = {c["cell"]: c for c in grid_cells(ctx["grid"])}
    cell = cells[cell_id]
    out_json = work / "stats" / f"{cell_id}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())
    aps = _aps_us(ctx["paths"])
    evs, units = [], []
    for j, (a, b) in enumerate(ctx["segs"]):
        unit = _unit_name(cell_id, j)
        argv = ["mvsec", "--sequence", "outdoor_day2", "--aps", str(a), str(b), "--split",
                "mvsec_tune",
                "--frames-cache", str(work / "aps_cache"), "--profile",
                ctx["grid"]["profile"], "--unit", unit, "--out", str(work / "units"),
                "--seed", str(seed)]
        argv += [f"--set={k}={v}" for k, v in cell_overrides(cell).items()]
        subprocess.run([sys.executable, "-m", "evflow.sim.v2e_runner", *argv], check=True)
        man = json.loads((work / "units" / f"{unit}.json").read_text())
        units.append({"unit": unit, "aps": [a, b], "wall_time_s": man["wall_time_s"],
                      "undersampling_warnings": man["warnings"]["undersampling"]})
        evs.append(_store_events(work / "units" / f"{unit}.h5"))
    doc = {**cell, "overrides": cell_overrides(cell), "units": units,
           **_segment_stats(evs, aps, ctx)}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc) + "\n")
    return doc


def cmd_real(work: Path, grid_key: str = "calibration_grid") -> dict:
    ctx = _ctx(grid_key)
    out_json = work / "stats" / "real.json"
    aps = _aps_us(ctx["paths"])
    # export the segments' APS frames once, before cells run concurrently on the same cache
    from evflow.sim.v2e_runner import export_mvsec_aps

    src = Path(ctx["paths"]["mvsec"]["root"]) / "outdoor_day" / "outdoor_day2_data.hdf5"
    for a, b in ctx["segs"]:
        export_mvsec_aps(src, work / "aps_cache" / f"outdoor_day2_left_aps_{a:06d}_{b:06d}", a, b)
    doc = _segment_stats(_real_segment_events(ctx, aps), aps, ctx)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc) + "\n")
    return doc


def _lag(ctx: dict, aps: np.ndarray, work: Path, cell_id: str, real: list[dict]) -> dict:
    """NCC-vs-lag profile of one cell over the calibration windows of every segment."""
    g = ctx["grid"]
    vals: dict[float, list] = {}
    for j, (a, b) in enumerate(ctx["segs"]):
        syn = _store_events(work / "units" / f"{_unit_name(cell_id, j)}.h5")
        unit = {"aps": [a, b], "owned_window_starts": [a, b - 1],
                "stats_from_window": a + int(g["warmup_frames"])}
        check_windows_inside_tune(ctx["tune"], F.windows(aps, F.owned_window_starts(unit)))
        for f, v in F.unit_lag_ncc(real[j], syn, aps, unit, 346, 260,
                                   float(g["ncc_rule"]["blur_sigma_px"])).items():
            vals.setdefault(f, []).append(v)
    return F.lag_summary(vals)


def timing_choice(rows: list[dict], max_abs_lag: float, factor: float,
                  min_halfwidth: float) -> dict:
    """Best cell and randomisation range among the lag-eligible cells."""
    elig = [r for r in rows if lag_eligible(r["lag"], max_abs_lag)]
    if not elig:
        raise RuntimeError("no calibration cell is lag-eligible")
    objs = {r["cell"]: r["objective"] for r in elig}
    argmin = min(objs, key=lambda k: (objs[k], k))
    keys = ("cell",) + tuple(GRID_FLAGS)
    cells = [{k: r[k] for k in keys} for r in elig]
    return {"eligible": [r["cell"] for r in elig], "argmin": argmin,
            "argmin_params": next(c for c in cells if c["cell"] == argmin),
            "rand": rand_range(cells, objs, argmin, factor, min_halfwidth)}


def cmd_summarise_timing(work: Path, base_work: Path, out: Path = RESULT_TIMING) -> dict:
    """Score every cell of both grids and choose among the lag-eligible ones."""
    ctx = _ctx("calibration_grid_timing")
    base_ctx = _ctx()
    g = ctx["grid"]
    if ctx["segs"] != base_ctx["segs"] or g["seed"] != base_ctx["grid"]["seed"]:
        raise RuntimeError("both grids must use the same segments and seed")
    real = json.loads((work / "stats" / "real.json").read_text())
    real0 = json.loads((base_work / "stats" / "real.json").read_text())
    if real["hist"] != real0["hist"]:
        raise RuntimeError("real-event statistics differ between the two work dirs")
    rh = {k: np.asarray(v) for k, v in real["hist"].items()}
    aps = _aps_us(ctx["paths"])
    real_ev = _real_segment_events(ctx, aps)
    rows = []
    for grid_key, c_ctx, w in (("calibration_grid", base_ctx, base_work),
                               ("calibration_grid_timing", ctx, work)):
        for c in grid_cells(c_ctx["grid"]):
            d = json.loads((w / "stats" / f"{c['cell']}.json").read_text())
            obj, per = S.objective(rh, {k: np.asarray(v) for k, v in d["hist"].items()})
            rows.append({**c, "grid": grid_key, "objective": obj, "w1_normalised": per,
                         "n_events": d["n_events"], "units": d["units"], "hist": d["hist"],
                         "lag": _lag(c_ctx, aps, w, c["cell"], real_ev)})
    rule = g["lag_rule"]
    choice = timing_choice(rows, float(rule["max_abs_peak_lag_frames"]),
                           float(g["rand_rule"]["factor"]), float(g["rand_rule"]["min_halfwidth"]))
    doc = {
        "kind": "v2e_calibration_timing", "split": "mvsec_tune",
        "segments_aps": ctx["segs"], "seed": int(g["seed"]), "profile": g["profile"],
        "grids": {"calibration_grid": {k: base_ctx["grid"][k] for k in GRID_FLAGS},
                  "calibration_grid_timing": {k: g[k] for k in GRID_FLAGS}},
        "lag_rule": rule, "lag_fractions_of_aps_interval": list(F.LAG_FRACTIONS),
        "stat_definition": {"stats": list(S.STATS),
                            "objective": "mean over stats of W1(real, syn) / std(real)",
                            "warmup_frames": g["warmup_frames"], "block_ms": g["block_ms"]},
        "real": {"n_events": real["n_events"], "hist": real["hist"]},
        "cells": rows, **choice,
    }
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cell")
    c.add_argument("--cell", required=True)
    c.add_argument("--work", type=Path, required=True)
    r = sub.add_parser("real")
    r.add_argument("--work", type=Path, required=True)
    t = sub.add_parser("summarise-timing")
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--base-work", type=Path, required=True)
    t.add_argument("--out", type=Path, default=RESULT_TIMING)
    cl = sub.add_parser("cells")
    for q in (c, r, cl):
        q.add_argument("--grid", default="calibration_grid")
    a = ap.parse_args(argv)
    if a.cmd == "cells":
        for cell in grid_cells(resolve_grid(_load(PROFILES), a.grid)):
            print(cell["cell"])
        return 0
    if a.cmd == "cell":
        seed = int(resolve_grid(_load(PROFILES), a.grid)["seed"])
        d = cmd_cell(a.cell, a.work, seed, a.grid)
        print(json.dumps({"cell": a.cell, "n_events": d["n_events"]}))
    elif a.cmd == "real":
        d = cmd_real(a.work, a.grid)
        print(json.dumps({"real_n_events": d["n_events"]}))
    else:
        d = cmd_summarise_timing(a.work, a.base_work, a.out)
        print(json.dumps({"argmin": d["argmin"], "eligible": d["eligible"],
                          "argmin_params": d["argmin_params"],
                          "rand": {k: d["rand"][k] for k in ("thres_range", "sigma_range")}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
