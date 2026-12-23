"""Combine the MVSEC and DSEC evaluation units into the files the tables are built from.

    python scripts/summarise_eval.py

``results/eval/aggregate.json``: ``entries`` holds the seed mean, seed range and bootstrap interval
per arm, representation and unit; ``units`` holds the baselines and the single-seed runs.
``results/eval/paired.json``: EPE differences on the same windows with paired bootstrap intervals,
i.e. the simulator gap (v2e-trained minus real-trained), the share of the gap closed by threshold
randomisation, the gap per representation, and each model on v2e versus real test events. Pooled
rows average the four MVSEC sequences and resample each one independently.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from evflow.eval import study, study_maritime
from evflow.eval.bootstrap import (
    block_length,
    moving_block_ci,
    paired_block_ci,
    stratified_paired_ci,
)

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "eval"
METRICS = ("epe", "outlier_pct", "npe_1", "npe_2", "npe_3", "ae_deg", "fwl")


def _boot() -> dict:
    b = yaml.safe_load((REPO / "configs/evflow.yaml").read_text())["metrics"]["bootstrap"]
    return {"block_seconds": float(b["block_seconds"]), "resamples": int(b["resamples"]),
            "ci": float(b["ci"]), "seed": 0}


def _load_npz(doc: dict, cache: dict) -> dict[str, np.ndarray]:
    path = REPO / doc["per_window_npz"]
    if path not in cache:
        with np.load(path) as z:
            cache[path] = {k: z[k] for k in z.files}
    return cache[path]


def _scored(pw: dict, metric: str) -> np.ndarray:
    ok = np.isfinite(pw[metric])
    return ok if metric == "fwl" else ok & (pw["n_px"] > 0)


class Units:
    """Per-unit JSON and per-window arrays, keyed by (tier, arm, rep, dataset, seq, dt)."""

    def __init__(self, present: list[dict]) -> None:
        self.groups: dict[tuple, list[dict]] = defaultdict(list)
        self.npz: dict = {}
        for u in present:
            rep = u.get("representation") if u["kind"] == "network" else "baseline"
            self.groups[(u["tier"], u["arm"], rep, u["dataset"], u["sequence"],
                         u["dt"])].append(u)

    def per_window(self, key: tuple, seeds: tuple[int, ...] | None = None) -> list[dict]:
        units = self.groups.get(key, [])
        if seeds is not None:
            units = [u for u in units if u.get("seed") in seeds]
        out = []
        for u in sorted(units, key=lambda u: u.get("seed") or 0):
            out.append(_load_npz(u["doc"], self.npz))
        if out:
            ref = out[0]["index"]
            if any(not np.array_equal(p["index"], ref) for p in out[1:]):
                raise SystemExit(f"{key}: seeds evaluated on different windows")
        return out

    def series(self, key: tuple, metric: str = "epe",
               seeds: tuple[int, ...] | None = None) -> dict | None:
        """Seed-mean per-window series (all windows; scored = scored in every seed)."""
        pws = self.per_window(key, seeds)
        if not pws:
            return None
        ok = np.logical_and.reduce([_scored(p, metric) for p in pws])
        vals = np.mean([np.where(ok, p[metric], 0.0) for p in pws], axis=0)
        return {"index": pws[0]["index"], "t_start_us": pws[0]["t_start_us"], "ok": ok,
                "v": vals, "n_seeds": len(pws)}


def load_units(expected: list[dict]) -> tuple[list[dict], list[str]]:
    present, missing = [], []
    for u in expected:
        p = REPO / u["path"]
        if p.exists():
            present.append({**u, "doc": json.loads(p.read_text())})
        else:
            missing.append(u["path"])
    return present, missing


def single_units(present: list[dict]) -> list[dict]:
    """Baselines, the seed-1337 runs of the representation comparison, and the maritime arms."""
    keep = [u for u in present if u["kind"] == "baseline"
            or (u["tier"] == "T1" and u["dataset"] == "mvsec" and u["arm"] in study.ABLATION_ARMS
                and u["seed"] == study.ABLATION_SEED)]
    for r in study_maritime.maritime_runs():
        for s in study.MVSEC_SEQS:
            for dt in study.DTS:
                p = REPO / study.network_path(r["arm"], r["seed"], study.stem("mvsec", s, dt))
                if p.exists():
                    keep.append({"tier": "T1", "arm": r["arm"], "seed": r["seed"],
                                 "representation": r["representation"], "dataset": "mvsec",
                                 "sequence": s, "dt": dt, "events": "real",
                                 "doc": json.loads(p.read_text())})
    return [{"tier": u["tier"], "arm": u["arm"], "seed": u.get("seed"),
             "representation": u.get("representation"), "dataset": u["dataset"],
             "sequence": u["sequence"], "dt": u["dt"], "events": u["events"],
             **{k: u["doc"][k] for k in ("metrics", "ci95", "n_windows")}} for u in keep]


def aggregates(units: Units, boot: dict) -> list[dict]:
    entries = []
    for key, us in sorted(units.groups.items(), key=lambda kv: str(kv[0])):
        tier, arm, rep, ds, seq, dt = key
        if rep == "baseline":
            continue
        us = sorted(us, key=lambda u: u["seed"])
        seeds = [u["seed"] for u in us]
        e = {"tier": tier, "arm": arm, "model": "evflownet", "representation": rep, "dataset": ds,
             "sequence": seq, **({"dt": dt} if ds == "mvsec" else {"window_ms": 100}),
             "events": us[0]["events"], "seeds": seeds,
             "seeds_complete": sorted(seeds) == sorted(study.expected_seeds(arm, rep)),
             "metrics": {}, "per_seed": {}, "seed_range": {}, "ci95": {}, "n_windows": {}}
        for m in METRICS:
            per_seed = {str(u["seed"]): u["doc"]["metrics"][m] for u in us}
            e["per_seed"][m] = per_seed
            s = units.series(key, m)
            if s is None or not s["ok"].any():
                e["metrics"][m] = e["ci95"][m] = e["seed_range"][m] = None
                continue
            v = s["v"][s["ok"]]
            e["metrics"][m] = float(v.mean())
            vals = [x for x in per_seed.values() if x is not None]
            e["seed_range"][m] = [min(vals), max(vals)] if vals else None
            # the per-seed JSON means are over the same windows, so their mean is the seed mean
            if vals and abs(np.mean(vals) - e["metrics"][m]) > 1e-9:
                raise SystemExit(f"{key} {m}: seed mean {e['metrics'][m]} != mean of JSON "
                                 f"{np.mean(vals)} (scored windows differ between seeds)")
            block = block_length(s["t_start_us"], boot["block_seconds"])
            e["ci95"][m] = list(moving_block_ci(v, block=block, resamples=boot["resamples"],
                                                ci=boot["ci"], seed=boot["seed"]))
            e["n_windows"][m] = int(s["ok"].sum())
            e["block_windows"] = block
        entries.append(e)
    return entries


def _mean(a):
    return a.mean(-1)


def _strata(units: Units, spec: dict[str, tuple], seqs: list[str], dt) -> list[dict] | None:
    """Per sequence: the seed-mean EPE series on the windows scored in all of them."""
    out = []
    for seq in seqs:
        ss = {}
        for name, (tier, arm, rep, ds, seeds) in spec.items():
            s = units.series((tier, arm, rep, ds, seq, dt), "epe", seeds)
            want = len(seeds) if seeds else (len(study.expected_seeds(arm, rep))
                                             if rep != "baseline" else 1)
            if s is None or s["n_seeds"] != want:
                return None     # incomplete: rendered as a missing cell
            ss[name] = s
        idx = [s["index"] for s in ss.values()]
        if any(not np.array_equal(i, idx[0]) for i in idx[1:]):
            raise SystemExit(f"{seq} dt{dt}: series on different windows")
        ok = np.logical_and.reduce([s["ok"] for s in ss.values()])
        first = next(iter(ss.values()))
        out.append({"sequence": seq, "t": first["t_start_us"][ok],
                    "series": {k: s["v"][ok] for k, s in ss.items()}})
    return out


def _gap(a: str, b: str):
    return lambda s: _mean(s[a]) - _mean(s[b])


def _closure(s):
    return 1.0 - (_mean(s["rand"]) - _mean(s["real"])) / (_mean(s["fixed"]) - _mean(s["real"]))


def _pooled(fn):
    """Statistic of the per-sequence means averaged over sequences."""
    def stat(strata):
        means = [{k: _mean(v)[..., None] for k, v in st.items()} for st in strata]
        avg = {k: np.mean([m[k] for m in means], axis=0) for k in means[0]}
        return fn(avg)
    return stat


def paired_entry(units: Units, boot: dict, *, table: str, tier: str, comparison: str,
                 spec: dict, stat, seqs: list[str], dt, ds: str, definition: str,
                 pooled: bool, same_seed: bool = False) -> dict | None:
    strata = _strata(units, spec, seqs, dt)
    if strata is None:
        return None
    blocks = [block_length(st["t"], boot["block_seconds"]) for st in strata]
    kw = {"resamples": boot["resamples"], "ci": boot["ci"], "seed": boot["seed"]}
    if pooled:
        est, lo, hi = stratified_paired_ci([st["series"] for st in strata], _pooled(stat),
                                           blocks=blocks, **kw)
    else:
        est, lo, hi = paired_block_ci(strata[0]["series"], stat, block=blocks[0], **kw)
    series = {}
    for k, (t, arm, rep, _, seeds) in spec.items():
        series[k] = {"tier": t, "arm": arm, "representation": rep,
                     "seeds": list(seeds) if seeds else "all"}
    out = {"table": table, "tier": tier, "comparison": comparison, "metric": "epe",
           "dataset": ds, "sequence": "pooled" if pooled else seqs[0],
           **({"dt": dt} if ds == "mvsec" else {}),
           "estimate": est, "ci95": [lo, hi],
           "ci_scope": "windows only (each arm's seed mean held fixed); between-seed variation "
                       "is in seed_pairings",
           "n_windows": {st["sequence"]: int(st["t"].size) for st in strata},
           "block_windows": dict(zip([st["sequence"] for st in strata], blocks, strict=True)),
           "series": series, "definition": definition}
    sp = seed_pairings(units, spec, stat, seqs, dt, pooled, same_seed=same_seed)
    if sp is not None:
        out["seed_pairings"] = sp
    return out


def seed_pairings(units: Units, spec: dict, stat, seqs: list[str], dt, pooled: bool, *,
                  same_seed: bool) -> dict | None:
    """Point estimate for every combination of single training seeds, or for the same seed in
    every series (``same_seed``)."""
    multi = [k for k, (_, arm, rep, _, seeds) in spec.items()
             if seeds is None and arm in study.CORE_ARMS and rep == study.MAIN_REP]
    if not multi:
        return None
    combos = ([dict.fromkeys(multi, s) for s in study.CORE_SEEDS] if same_seed else
              [dict(zip(multi, c, strict=True)) for c in
               itertools.product(study.CORE_SEEDS, repeat=len(multi))])
    values = {}
    for c in combos:
        sp = {k: (*v[:4], (c[k],) if k in c else v[4]) for k, v in spec.items()}
        strata = _strata(units, sp, seqs, dt)
        if strata is None:
            return None
        ser = [st["series"] for st in strata]
        v = _pooled(stat)(ser) if pooled else stat(ser[0])
        values[",".join(f"{k}:{c[k]}" for k in multi)] = float(np.asarray(v).item())
    vals = list(values.values())
    return {"rule": "same seed in every series" if same_seed else
            "all combinations of single seeds across arms", "n": len(vals),
            "range": [min(vals), max(vals)], "values": values}


def mark_seed_stability(closure: dict, gap: dict | None) -> None:
    """Flag the closure as seed-unstable when the fixed-threshold gap is <= 0 for some pair of
    seeds; its range then covers only the pairings with a positive gap."""
    sp, gsp = closure.get("seed_pairings"), (gap or {}).get("seed_pairings")
    if sp is None or gsp is None:
        return
    def den(key):
        d = dict(kv.split(":") for kv in key.split(","))
        return gsp["values"][f"v2e:{d['fixed']},real:{d['real']}"]
    ok = {k: v for k, v in sp["values"].items() if den(k) > 0}
    bad_gaps = sum(v <= 0 for v in gsp["values"].values())
    closure["seed_unstable"] = bad_gaps > 0
    closure["n_fixed_gap_pairings_nonpositive"] = f"{bad_gaps} of {gsp['n']}"
    sp["range"] = [min(ok.values()), max(ok.values())] if ok else None
    sp["n_defined"] = len(ok)


def paired(units: Units, boot: dict) -> list[dict]:
    entries = []
    rep = study.MAIN_REP
    core = None   # all seeds present

    def add(**kw):
        for pooled, seqs in [(False, [s]) for s in study.MVSEC_SEQS] + [(True,
                                                                        list(study.MVSEC_SEQS))]:
            e = paired_entry(units, boot, seqs=seqs, pooled=pooled, ds="mvsec", **kw)
            if e is not None:
                entries.append(e)
                if kw["comparison"] == "gap_v2e_fixed_sup":
                    gaps[(kw["tier"], kw["dt"], e["sequence"])] = e

    gaps: dict = {}
    for tier in ("T1", "T2"):
        for dt in study.DTS:
            for arm in ("v2e_fixed_sup", "v2e_rand_sup"):
                add(table="simulator_gap", tier=tier, comparison=f"gap_{arm}", dt=dt,
                    spec={"v2e": (tier, arm, rep, "mvsec", core),
                          "real": (tier, "real_sup", rep, "mvsec", core)},
                    stat=_gap("v2e", "real"),
                    definition=f"EPE({arm}) - EPE(real_sup), 3-seed means per window")
            before = len(entries)
            add(table="simulator_gap", tier=tier, comparison="closure_v2e_rand_sup", dt=dt,
                spec={"fixed": (tier, "v2e_fixed_sup", rep, "mvsec", core),
                      "rand": (tier, "v2e_rand_sup", rep, "mvsec", core),
                      "real": (tier, "real_sup", rep, "mvsec", core)},
                stat=_closure,
                definition="1 - gap(v2e_rand_sup) / gap(v2e_fixed_sup), 3-seed means; undefined "
                           "(null) when the CI of gap(v2e_fixed_sup) includes 0 or lies below")
            for e in entries[before:]:
                g = gaps.get((tier, dt, e["sequence"]))
                if g is None or g["ci95"][0] <= 0:
                    e.update(estimate=None, ci95=None, undefined_reason=(
                        "gap(v2e_fixed_sup) CI includes 0 or lies below it"))
                mark_seed_stability(e, g)
            add(table="simulator_gap", tier=tier, comparison="gap_selfsup", dt=dt,
                spec={"v2e": (tier, "v2e_selfsup", rep, "mvsec", core),
                      "real": (tier, "real_selfsup", rep, "mvsec", core)},
                stat=_gap("v2e", "real"),
                definition="EPE(v2e_selfsup) - EPE(real_selfsup), one seed each")
    for r in study.ABLATION_REPS:
        for dt in study.DTS:
            s1 = (study.ABLATION_SEED,)
            add(table="representation", tier="T1", comparison=f"gap_v2e_fixed_sup_{r}", dt=dt,
                spec={"v2e": ("T1", "v2e_fixed_sup", r, "mvsec", s1),
                      "real": ("T1", "real_sup", r, "mvsec", s1)},
                stat=_gap("v2e", "real"),
                definition=f"EPE(v2e_fixed_sup) - EPE(real_sup), {r}, seed {study.ABLATION_SEED}")
    for arm in study.MVSEC_ARMS + ("zero_flow",):
        r = "baseline" if arm == "zero_flow" else rep
        for dt in study.DTS:
            add(table="v2e_vs_real_events", tier="T2", comparison=f"t2_minus_t1_{arm}", dt=dt,
                spec={"t2": ("T2", arm, r, "mvsec", core), "t1": ("T1", arm, r, "mvsec", core)},
                stat=_gap("t2", "t1"), same_seed=True,
                definition=f"EPE({arm} on v2e test events) - EPE(same model on real test events),"
                           " same windows and GT; each stream's own sparse mask")
    return entries


def _write(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {path.relative_to(REPO)}")


def main() -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    present, missing = load_units(study.expected_units(study.trained_runs()))
    boot = _boot()
    units = Units(present)
    _write(OUT / "aggregate.json", {"kind": "eval_seed_aggregate", "bootstrap": boot,
                                    "entries": aggregates(units, boot),
                                    "units": single_units(present)})
    _write(OUT / "paired.json", {
        "kind": "eval_paired_bootstrap",
        "bootstrap": {**boot, "method": "paired moving-block (same window indices for every "
                      "series); pooled rows: independent per sequence, mean of sequence means"},
        "entries": paired(units, boot)})
    print(f"{len(present)} units, missing {len(missing)}")
    for p in missing:
        print(f"  {p}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
