"""Maritime v2e corpus: SMD on-board segments and LaRS clips at 640x360.

    trial            one SMD segment and one LaRS clip at the lowest threshold
    smd_train        8 videos, [0, 5.6] s
    smd_test         3 videos, [0, 10] s or to the last frame
    lars_train       110 clips, every k-th
    lars_eval_ct{m}  40 clips, every k-th, contrast threshold x 0.67, 1.0 and 1.5

    python -m evflow.sim.maritime_corpus plan
    python -m evflow.sim.maritime_corpus units [--corpus smd_test] [--exclude trial]
    python -m evflow.sim.maritime_corpus unit --key smd_test/smd_MVI_0790_VIS_OB
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from evflow.io import lars as lars_io
from evflow.io import smd as smd_io
from evflow.sim.corpus import ct_overrides
from evflow.sim.splits import load_split

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "v2e_corpus_maritime.yaml"
PROFILES = REPO / "configs" / "v2e_profiles.yaml"
PATHS = REPO / "configs" / "paths.local.yaml"


# ---------------------------------------------------------------------------------------------
# unit rules

def ct_tag(m: float) -> str:
    return f"ct{int(round(100 * float(m))):03d}"


def ct_variant_overrides(base_args: dict, m: float) -> dict[str, str]:
    """Multiply the calibrated thresholds and sigma by ``m``; no override for ``m = 1``."""
    if abs(float(m) - 1.0) < 1e-12:
        return {}
    pos, neg = float(base_args["--pos_thres"]), float(base_args["--neg_thres"])
    if pos != neg:
        raise ValueError("CT variants assume symmetric thresholds")
    return ct_overrides(round(pos * m, 6), round(float(base_args["--sigma_thres"]) * m, 6))


def _unit(key_corpus, name, *, split, source, profile, seed, overrides, ct, video_s,
          n_frames, **extra) -> dict:
    return {"key": f"{key_corpus}/{name}", "corpus": key_corpus, "name": name, "split": split,
            "source": source, "profile": profile, "overrides": overrides, "seed": int(seed),
            "ct_multiplier": float(ct), "n_frames": int(n_frames), "video_s": float(video_s),
            **extra}


def smd_unit(corpus, split, video, probe, start_s, stop_s, *, profile, seed, name=None,
             overrides=None, ct=1.0) -> dict:
    seg = smd_io.segment(start_s, stop_s, probe["fps"], probe["n_frames"])
    stem = Path(video).stem
    return _unit(corpus, name or f"smd_{stem}", split=split, source="smd", profile=profile,
                 seed=seed, overrides=overrides or {}, ct=ct, video_s=seg["video_s"],
                 n_frames=seg["n_frames"], video=f"{stem}.avi", fps=probe["fps"],
                 segment_s=[seg["start_s"], seg["stop_s"]],
                 frames=[seg["first_frame"], seg["last_frame"]], keyframes_local=[])


def lars_unit(corpus, split, subset, clip, fps, *, profile, seed, name=None, overrides=None,
              ct=1.0) -> dict:
    n = int(clip["last"]) - int(clip["first"]) + 1
    return _unit(corpus, name or f"lars_{clip['clip']}", split=split, source="lars",
                 profile=profile, seed=seed, overrides=overrides or {}, ct=ct,
                 video_s=round((n - 1) / fps, 4), n_frames=n, subset=subset,
                 clip=lars_io.clip_spec(clip), fps=float(fps),
                 keyframes=list(clip["keyframes"]),
                 keyframes_local=lars_io.keyframe_indices(clip))


def plan_units(cfg: dict, profiles: dict, splits: dict[str, dict],
               smd_probe: dict[str, dict]) -> list[dict]:
    """Ordered unit list (trials first). ``smd_probe[stem] = {fps, n_frames}``."""
    from evflow.sim.v2e_runner import resolve_profile

    prof, seed = cfg["profile"], int(cfg["seed"])
    base = resolve_profile(profiles, prof)["args"]
    fps_lars = float(profiles["lars"]["assumed_fps"])
    units: list[dict] = []

    tr = cfg["trials"]
    v = splits[tr["smd"]["split"]]["videos"][int(tr["smd"]["video_index"])]
    units.append(smd_unit("trial", tr["smd"]["split"], v, smd_probe[v], tr["smd"]["start_s"],
                          tr["smd"]["stop_s"], profile=prof, seed=seed, name=f"trial_smd_{v}"))
    ls = splits[tr["lars"]["split"]]
    c = lars_io.every_kth(ls["clips"], int(cfg["lars"]["lars_train"]["n_clips"]))[
        int(tr["lars"]["clip_index"])]
    m = float(tr["lars"]["ct"])
    units.append(lars_unit("trial", ls["split"], ls["subset"], c, fps_lars, profile=prof,
                           seed=seed, name=f"trial_lars_{ct_tag(m)}_{c['clip']}",
                           overrides=ct_variant_overrides(base, m), ct=m))

    for corpus, s in cfg["smd"].items():
        sp = splits[s["split"]]
        for v in sp["videos"]:
            units.append(smd_unit(corpus, sp["split"], v, smd_probe[v], s["start_s"],
                                  s["stop_s"], profile=prof, seed=seed))

    lt = cfg["lars"]["lars_train"]
    sp = splits[lt["split"]]
    for c in lars_io.every_kth(sp["clips"], int(lt["n_clips"])):
        units.append(lars_unit("lars_train", sp["split"], sp["subset"], c, fps_lars,
                               profile=prof, seed=seed))

    le = cfg["lars"]["lars_eval"]
    sp = splits[le["split"]]
    chosen = lars_io.every_kth(sp["clips"], int(le["n_clips"]))
    for m in sorted(float(x) for x in cfg["ct_variants"]):
        ov = ct_variant_overrides(base, m)
        for c in chosen:
            units.append(lars_unit(f"lars_eval_{ct_tag(m)}", sp["split"], sp["subset"], c,
                                   fps_lars, profile=prof, seed=seed, overrides=ov, ct=m))

    keys = [u["key"] for u in units]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate unit keys")
    for u in units:
        if u["video_s"] > 60.0:            # v2e keeps time in float32
            raise ValueError(f"{u['key']} spans {u['video_s']} s > 60 s")
    return units


# ---------------------------------------------------------------------------------------------
# I/O

def _yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text())


def _paths() -> dict:
    return _yaml(PATHS)


def out_root(paths: dict, cfg: dict | None = None) -> Path:
    cfg = cfg or _yaml(CONFIG)
    return Path(paths["outputs"]["events"]) / cfg["out_root"]


def build_plan() -> dict:
    cfg, prof, paths = _yaml(CONFIG), _yaml(PROFILES), _paths()
    names = {s["split"] for s in cfg["smd"].values()} | {
        s["split"] for s in cfg["lars"].values()} | {t["split"] for t in cfg["trials"].values()}
    splits = {n: load_split(n) for n in sorted(names)}
    vids = sorted({v for n in names if n.startswith("smd") for v in splits[n]["videos"]})
    probe = {v: smd_io.probe(smd_io.video_path(paths["smd"]["onboard"], v)) for v in vids}
    units = plan_units(cfg, prof, splits, probe)
    return {"kind": "v2e_corpus_plan", "config": "configs/v2e_corpus_maritime.yaml",
            "lars_assumed_fps": float(prof["lars"]["assumed_fps"]), "units": units}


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


def unit_argv(u: dict, root: Path) -> list[str]:
    common = ["--profile", u["profile"], "--unit", u["name"], "--out", str(root / u["corpus"]),
              "--seed", str(u["seed"])]
    if u["source"] == "smd":
        argv = ["smd", "--video", u["video"], "--start", repr(u["segment_s"][0]),
                "--stop", repr(u["segment_s"][1]), "--frames-cache", str(root / "frames_cache")]
    else:
        argv = ["lars", "--subset", u["subset"], "--clip", u["clip"]]
    return argv + common + [f"--set={k}={v}" for k, v in u["overrides"].items()]


def cmd_unit(key: str) -> None:
    paths = _paths()
    plan = load_plan(paths)
    u = next((u for u in plan["units"] if u["key"] == key), None)
    if u is None:
        raise SystemExit(f"unknown unit {key!r}")
    subprocess.run([sys.executable, "-m", "evflow.sim.v2e_runner", *unit_argv(u, out_root(paths))],
                   check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    u = sub.add_parser("units")
    u.add_argument("--corpus", action="append", help="only these corpora (repeatable)")
    u.add_argument("--exclude", action="append", default=[], help="skip these corpora")
    one = sub.add_parser("unit")
    one.add_argument("--key", required=True, help="<corpus>/<name>")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        d = cmd_plan()
        by: dict = {}
        for x in d["units"]:
            b = by.setdefault(x["corpus"], [0, 0.0])
            b[0] += 1
            b[1] += x["video_s"]
        print(json.dumps({k: {"units": n, "video_s": round(v, 2)} for k, (n, v) in by.items()}))
    elif a.cmd == "units":
        for x in load_plan()["units"]:
            if (a.corpus is None or x["corpus"] in a.corpus) and x["corpus"] not in a.exclude:
                print(x["key"])
    else:
        cmd_unit(a.key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
