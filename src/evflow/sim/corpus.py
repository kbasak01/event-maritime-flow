"""MVSEC v2e(APS) corpus: synthetic events from the APS frames of the real recordings.

configs/v2e_corpus_mvsec.yaml and the splits define an ordered list of units:

    trial      2 x 5 s of the tune slice at the threshold extremes
    tune       the 60 s tune slice
    test       every test window, in chunks of at most 60 s
    train_cal  4 x 60 s training clips, calibrated profile
    rand{k}    the same clips, contrast threshold drawn per clip, k = 0..3

A unit owns a run of APS window starts. Test chunks overlap (warm-up before the first owned window,
``max_dt`` frames after the last), so every test window is owned by exactly one unit.

    python -m evflow.sim.corpus plan        # -> <events>/<out_root>/corpus_plan.json
    python -m evflow.sim.corpus prepare     # export the APS frames
    python -m evflow.sim.corpus units [--corpus trial]
    python -m evflow.sim.corpus unit --key test/test_indoor_flying1_p0
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from evflow.sim.splits import MAX_LEAD_FRAMES, check_aps_in_split, load_split

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "v2e_corpus_mvsec.yaml"
PROFILES = REPO / "configs" / "v2e_profiles.yaml"
PATHS = REPO / "configs" / "paths.local.yaml"
TRAIN_SEQ = "outdoor_day2"


# ---------------------------------------------------------------------------------------------
# unit rules

def frames_in(aps_us: np.ndarray, t0: int, t1: int) -> tuple[int, int]:
    """Inclusive APS frame range with timestamps in [t0, t1)."""
    i0 = int(np.searchsorted(aps_us, t0, side="left"))
    i1 = int(np.searchsorted(aps_us, t1, side="left")) - 1
    return i0, i1


def train_clips(split: dict, aps_us: np.ndarray, n_clips: int, clip_s: float,
                range_index: int) -> list[tuple[int, int]]:
    """``n_clips`` clips of ``clip_s`` seconds, evenly spaced over ``ranges_us[range_index]``."""
    r0, r1 = (int(v) for v in split["ranges_us"][range_index])
    clip_us = int(round(clip_s * 1e6))
    starts = [int(round(t)) for t in np.linspace(r0, r1 - clip_us, n_clips)]
    return [frames_in(aps_us, s, s + clip_us) for s in starts]


def chunk_test_sequence(seq: dict, aps_us: np.ndarray, warmup: int, max_unit_s: float,
                max_dt: int) -> list[dict]:
    """Fewest equal chunks of the window starts whose units span at most ``max_unit_s``."""
    w = seq["windows"]
    first_start = min(int(v["aps_first"]) for v in w.values())
    last_start = max(int(v["aps_last"]) for v in w.values())
    last_frame = max(int(v["aps_last"]) + int(k.removeprefix("dt")) for k, v in w.items())
    n_starts = last_start - first_start + 1
    for n in range(1, n_starts + 1):
        b = [first_start + int(round(j * n_starts / n)) for j in range(n + 1)]
        units = []
        for j in range(n):
            first = max(b[j] - warmup, 0)
            last = min(b[j + 1] - 1 + max_dt, last_frame)
            units.append({"aps": [first, last], "owned": [b[j], b[j + 1] - 1],
                          "lead_frames": max(first_start - first, 0)})
        if all(aps_us[u["aps"][1]] - aps_us[u["aps"][0]] <= max_unit_s * 1e6 for u in units):
            return units
    raise ValueError(f"{seq['sequence']}: cannot chunk to <= {max_unit_s} s")


def rand_draws(randomise: dict, draw_seed: int, n_clips: int) -> list[dict]:
    """Contrast threshold log-uniform in ``thres_range`` and sigma uniform in ``sigma_range``,
    drawn in (corpus, clip) order."""
    lo, hi = (float(v) for v in randomise["thres_range"])
    slo, shi = (float(v) for v in randomise["sigma_range"])
    rng = np.random.default_rng(draw_seed)
    out = []
    for k in range(int(randomise["corpora"])):
        for c in range(n_clips):
            th = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            sg = float(rng.uniform(slo, shi))
            out.append({"corpus": k, "clip": c, "pos_neg_thres": round(th, 6),
                        "sigma_thres": round(sg, 6)})
    return out


def ct_overrides(thres: float, sigma: float) -> dict[str, str]:
    return {"--pos_thres": repr(float(thres)), "--neg_thres": repr(float(thres)),
            "--sigma_thres": repr(float(sigma))}


def _unit(name, corpus, split, sequence, aps, owned, lead, profile, seed, warmup,
          overrides=None, **extra) -> dict:
    return {"name": name, "corpus": corpus, "split": split, "sequence": sequence,
            "aps": [int(aps[0]), int(aps[1])], "owned_window_starts": [int(owned[0]),
                                                                       int(owned[1])],
            "stats_from_window": int(aps[0]) + warmup, "lead_frames": int(lead),
            "profile": profile, "overrides": overrides or {}, "seed": int(seed), **extra}


def plan_units(cfg: dict, profiles: dict, splits: dict[str, dict],
               aps: dict[str, np.ndarray]) -> list[dict]:
    """Ordered unit list; every APS range is checked against its split."""
    W, max_dt = int(cfg["warmup_frames"]), int(cfg["max_dt"])
    if W > MAX_LEAD_FRAMES:
        raise ValueError("warmup_frames exceeds the runner's lead-frame limit")
    cal_prof, cal_seed = cfg["cal"]["profile"], int(cfg["cal"]["seed"])
    rnd = profiles["profiles"][cfg["rand"]["profile"]]["randomise"]
    units: list[dict] = []

    # trials at the randomisation extremes, from the start of the tune slice
    tr = cfg["trials"]
    t_split = splits[tr["split"]]
    f0 = int(t_split["aps"][0]["aps_first"])
    ext = {"lo": (rnd["thres_range"][0], rnd["sigma_range"][1]),
           "hi": (rnd["thres_range"][1], rnd["sigma_range"][0])}
    for e in tr["extremes"]:
        th, sg = ext[e]
        a = (f0, f0 + int(tr["n_frames"]) - 1)
        units.append(_unit(f"trial_rand_{e}", "trial", tr["split"], TRAIN_SEQ, a,
                           (a[0], a[1] - 1), 0, cfg["rand"]["profile"], cal_seed, W,
                           ct_overrides(th, sg), pos_neg_thres=float(th),
                           sigma_thres=float(sg)))

    # tune: the whole slice
    tune = splits[cfg["tune"]["split"]]
    for r in tune["aps"]:
        a = (int(r["aps_first"]), int(r["aps_last"]))
        units.append(_unit(f"tune_{TRAIN_SEQ}", "tune", tune["split"], TRAIN_SEQ, a,
                           (a[0], a[1] - 1), 0, cal_prof, cal_seed, W))

    # test: every window, chunked
    test = splits[cfg["test"]["split"]]
    for seq in test["sequences"]:
        s = seq["sequence"]
        chunks = chunk_test_sequence(seq, aps[s], W, float(cfg["max_unit_s"]), max_dt)
        for j, c in enumerate(chunks):
            units.append(_unit(f"test_{s}_p{j}", "test", test["split"], s, c["aps"],
                               c["owned"], c["lead_frames"], cal_prof, cal_seed, W))

    # train: calibrated, then randomised thresholds
    trc = cfg["train"]
    train = splits[trc["split"]]
    clips = train_clips(train, aps[TRAIN_SEQ], int(trc["n_clips"]), float(trc["clip_s"]),
                        int(trc["range_index"]))
    for c, a in enumerate(clips):
        units.append(_unit(f"train_clip{c}", "train_cal", train["split"], TRAIN_SEQ, a,
                           (a[0], a[1] - 1), 0, cal_prof, cal_seed, W, clip=c))
    for d in rand_draws(rnd, int(cfg["rand"]["draw_seed"]), len(clips)):
        k, c = d["corpus"], d["clip"]
        a = clips[c]
        units.append(_unit(f"train_clip{c}", f"rand{k}", train["split"], TRAIN_SEQ, a,
                           (a[0], a[1] - 1), 0, cfg["rand"]["profile"],
                           int(cfg["rand"]["seed_base"]) + 100 * k + c, W,
                           ct_overrides(d["pos_neg_thres"], d["sigma_thres"]), clip=c,
                           pos_neg_thres=d["pos_neg_thres"], sigma_thres=d["sigma_thres"]))

    for u in units:
        check_aps_in_split(splits[u["split"]], u["sequence"], u["aps"][0], u["aps"][1],
                           u["lead_frames"])
        u["key"] = f"{u['corpus']}/{u['name']}"
        u["video_s"] = round(float(aps[u["sequence"]][u["aps"][1]]
                                   - aps[u["sequence"]][u["aps"][0]]) / 1e6, 4)
        if u["video_s"] > float(cfg["max_unit_s"]):
            raise ValueError(f"{u['key']} spans {u['video_s']} s > max_unit_s")
    keys = [u["key"] for u in units]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate unit keys")
    return units


# ---------------------------------------------------------------------------------------------
# I/O

def _yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def _paths() -> dict:
    return _yaml(PATHS)


def _data_file(paths: dict, sequence: str) -> Path:
    scene = re.sub(r"\d+$", "", sequence)
    return Path(paths["mvsec"]["root"]) / scene / f"{sequence}_data.hdf5"


def out_root(paths: dict, cfg: dict | None = None) -> Path:
    cfg = cfg or _yaml(CONFIG)
    return Path(paths["outputs"]["events"]) / cfg["out_root"]


def build_plan() -> dict:
    from evflow.io.mvsec import read_aps_timestamps_us

    cfg, prof, paths = _yaml(CONFIG), _yaml(PROFILES), _paths()
    names = {cfg[k]["split"] for k in ("tune", "test", "train", "trials")}
    splits = {n: load_split(n) for n in names}
    seqs = {TRAIN_SEQ} | {s["sequence"] for s in splits[cfg["test"]["split"]]["sequences"]}
    aps = {s: read_aps_timestamps_us(_data_file(paths, s)) for s in sorted(seqs)}
    units = plan_units(cfg, prof, splits, aps)
    return {"kind": "v2e_corpus_plan", "config": "configs/v2e_corpus_mvsec.yaml",
            "units": units}


def _plan_file(paths: dict) -> Path:
    return out_root(paths) / "corpus_plan.json"


def load_plan(paths: dict | None = None) -> dict:
    return json.loads(_plan_file(paths or _paths()).read_text())


def cmd_plan() -> dict:
    paths = _paths()
    doc = build_plan()
    f = _plan_file(paths)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def cmd_prepare() -> int:
    from evflow.sim.v2e_runner import export_mvsec_aps, mvsec_cache_dir

    paths = _paths()
    plan = load_plan(paths)
    cache = out_root(paths) / "aps_cache"
    done = set()
    for u in plan["units"]:
        k = (u["sequence"], *u["aps"])
        if k in done:
            continue
        export_mvsec_aps(_data_file(paths, u["sequence"]),
                         mvsec_cache_dir(cache, u["sequence"], *u["aps"]), *u["aps"])
        done.add(k)
    return len(done)


def cmd_unit(key: str) -> None:
    paths = _paths()
    plan = load_plan(paths)
    u = next((u for u in plan["units"] if u["key"] == key), None)
    if u is None:
        raise SystemExit(f"unknown unit {key!r}")
    root = out_root(paths)
    argv = ["mvsec", "--sequence", u["sequence"], "--aps", str(u["aps"][0]), str(u["aps"][1]),
            "--split", u["split"], "--lead-frames", str(u["lead_frames"]),
            "--frames-cache", str(root / "aps_cache"), "--profile", u["profile"],
            "--unit", u["name"], "--out", str(root / u["corpus"]), "--seed", str(u["seed"])]
    argv += [f"--set={k}={v}" for k, v in u["overrides"].items()]
    subprocess.run([sys.executable, "-m", "evflow.sim.v2e_runner", *argv], check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    sub.add_parser("prepare")
    u = sub.add_parser("units")
    u.add_argument("--corpus", action="append", help="only these corpora (repeatable)")
    u.add_argument("--exclude", action="append", default=[], help="skip these corpora")
    one = sub.add_parser("unit")
    one.add_argument("--key", required=True, help="<corpus>/<name>")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        d = cmd_plan()
        by = {}
        for x in d["units"]:
            by.setdefault(x["corpus"], [0, 0.0])
            by[x["corpus"]][0] += 1
            by[x["corpus"]][1] += x["video_s"]
        print(json.dumps({k: {"units": n, "video_s": round(v, 2)} for k, (n, v) in by.items()}))
    elif a.cmd == "prepare":
        print(json.dumps({"aps_ranges_exported": cmd_prepare()}))
    elif a.cmd == "units":
        for x in load_plan()["units"]:
            if (a.corpus is None or x["corpus"] in a.corpus) and x["corpus"] not in a.exclude:
                print(x["key"])
    else:
        cmd_unit(a.key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
