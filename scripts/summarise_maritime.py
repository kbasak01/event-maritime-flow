"""Combine the maritime evaluation units into results/eval_maritime/summary.json.

    python scripts/summarise_maritime.py

One entry per arm, unit, class slice and metric. ``smd_test`` is the mean over the three videos
with a block bootstrap; the LaRS units use a cluster bootstrap over clips. Three-seed arms use the
per-window seed mean, and ``seed_range`` gives the range of the per-seed means.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from evflow.eval import maritime as em
from evflow.eval import study
from evflow.eval import study_maritime as sm
from evflow.eval.bootstrap import block_length, moving_block_ci, stratified_paired_ci

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "eval_maritime" / "summary.json"
RES = dict(resamples=1000, ci=0.95, seed=0)
BLOCK_S = 1.0
FRAME_PX = 640 * 360


def _npz(doc: dict) -> dict[str, np.ndarray]:
    p = REPO / doc["per_window_npz"]
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def _combine(pws: list[dict], key: str, common: np.ndarray | None = None
             ) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Seed-mean series, the windows finite in every seed (and in ``common``), per-seed means."""
    if not all(np.array_equal(pw["t_start_us"], pws[0]["t_start_us"]) for pw in pws):
        raise SystemExit(f"{key}: seeds were evaluated on different windows")
    vals = np.stack([pw[key] for pw in pws])
    ok = np.isfinite(vals).all(0)
    if common is not None:
        if common.shape != ok.shape:
            raise SystemExit(f"{key}: common-window mask does not match the windows")
        ok &= common
    per_seed = [float(v[ok].mean()) for v in vals] if ok.any() else []
    return vals.mean(0), ok, per_seed


def entry(tier, arm, model, seeds, unit, slc, metric, pws_by_seq,
          common: dict | None = None) -> dict | None:
    """One summary entry. ``pws_by_seq`` maps a sequence to the per-window dicts of its seeds.
    ``common`` restricts RSAT to the windows where it is finite for every model."""
    key = f"{metric}__{slc}"
    strata, blocks, per_seed_by_seq, n = [], [], [], 0
    cluster_vals = cluster_groups = None
    for seq, pws in pws_by_seq.items():
        v, ok, ps = _combine(pws, key, (common or {}).get((seq, slc)) if metric == "rsat"
                             else None)
        if not ok.any():
            continue
        strata.append({"v": v[ok]})
        # moving blocks need increasing window starts: SMD only (LaRS clips restart at 0 and
        # use the cluster bootstrap)
        blocks.append(block_length(pws[0]["t_start_us"][ok], BLOCK_S)
                      if unit.startswith("smd") else 1)
        per_seed_by_seq.append(ps)
        n += int(ok.sum())
        cluster_vals, cluster_groups = v[ok], pws[0]["group"][ok]
    if not strata:
        return None
    if unit == "smd_test":
        mean, lo, hi = stratified_paired_ci(
            strata, lambda ss: np.mean([s["v"].mean(axis=-1) for s in ss], axis=0),
            blocks=blocks, **RES)
        per_seed = list(np.mean(np.array(per_seed_by_seq), axis=0))
        ci_method = "stratified moving-block bootstrap over windows (each video, 1 s blocks)"
    elif unit.startswith("smd_"):
        mean = float(strata[0]["v"].mean())
        lo, hi = moving_block_ci(strata[0]["v"], block=blocks[0], **RES)
        per_seed = per_seed_by_seq[0]
        ci_method = "moving-block bootstrap over windows (1 s blocks)"
    else:
        mean = float(cluster_vals.mean())
        lo, hi = em.cluster_ci(cluster_vals, cluster_groups, **RES)
        per_seed = per_seed_by_seq[0]
        ci_method = "cluster bootstrap over clips"
    return {"tier": tier, "arm": arm, "model": model, "seeds": seeds, "unit": unit,
            "slice": slc, "metric": metric, "mean": float(mean),
            "window_set": "windows finite for every model" if metric == "rsat"
            else "windows finite for this model (model-independent masks)",
            "ci95": [float(lo), float(hi)],
            "seed_range": [float(min(per_seed)), float(max(per_seed))] if len(seeds) > 1
            else None, "n_windows": n, "ci_method": ci_method}


def main() -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    units = sm.expected_units(REPO)
    present, missing = [], []
    for u in units:
        (present if (REPO / u["path"]).exists() else missing).append(u)
    docs = {u["path"]: json.loads((REPO / u["path"]).read_text()) for u in present}
    # RSAT windows scored for every model of the matrix (per sequence and slice)
    common: dict[tuple, np.ndarray] = {}
    for u in present:
        if u["tier"] != "T3b":
            continue
        pw = _npz(docs[u["path"]])
        for slc in em.SLICES:
            k = f"rsat__{slc}"
            if k in pw:
                f = np.isfinite(pw[k])
                key = (u["sequence"], slc)
                common[key] = f if key not in common else (common[key] & f)

    groups: dict[tuple, list[dict]] = {}
    for m in sm.models(REPO):
        groups.setdefault((m["arm"], m["model"]), []).append(m)
    entries = []
    smd = sm.smd_videos(REPO)
    for (arm, model), ms in groups.items():
        seeds = sorted(m["seed"] for m in ms if m["seed"] is not None) or [None]
        if arm in study.CORE_ARMS and len(seeds) != len(study.CORE_SEEDS):
            continue
        for tier, keys in (("T3a", em.T3A_KEYS), ("T3b", em.T3B_KEYS)):
            def pws(ds, seq, _ms=ms, _tier=tier):
                out = []
                for m in _ms:
                    p = sm.t3_path(m["arm"], m["seed"], ds, seq, _tier)
                    if p not in docs:
                        return None
                    out.append(_npz(docs[p]))
                return out
            by_unit = {"smd_test": {v: pws("smd", v) for v in smd}}
            for v in smd:
                by_unit[f"smd_{v}"] = {v: by_unit["smd_test"][v]}
            by_unit["lars_eval_kf"] = {"lars_eval_kf": pws("lars", "lars_eval_kf")}
            by_unit["lars_eval_all"] = {"lars_eval_all": pws("lars", "lars_eval_all")}
            for unit, pbs in by_unit.items():
                if any(p is None for p in pbs.values()):
                    continue
                slices = em.SLICES if unit == "lars_eval_kf" else ("all",)
                for slc in slices:
                    for k in keys:
                        e = entry(tier, arm, model, seeds, unit, slc, k, pbs, common)
                        if e is not None:
                            entries.append(e)

    teacher = {}
    for unit, ds, seqs in (("smd_test", "smd", smd), ("lars_eval_kf", "lars", ["lars_eval_kf"]),
                           ("lars_eval_all", "lars", ["lars_eval_all"])):
        pw_list = []
        for s in seqs:
            p = sm.t3_path("zero_flow", None, ds, s, "T3a")
            if p in docs:
                pw_list.append(_npz(docs[p]))
        if len(pw_list) != len(seqs):
            continue
        teacher[unit] = {}
        for slc in (em.SLICES if unit == "lars_eval_kf" else ("all",)):
            row = {}
            for k in ("teacher_mask_coverage", "events_px_fraction"):
                v = np.concatenate([pw[f"{k}__{slc}"] for pw in pw_list])
                v = v[np.isfinite(v)]
                row[k] = float(v.mean()) if v.size else None
            sp = np.concatenate([pw[f"slice_px__{slc}"] for pw in pw_list])
            row["mean_slice_px_fraction"] = float(np.nanmean(sp) / FRAME_PX)
            row["n_windows"] = int(np.isfinite(sp).sum())
            teacher[unit][slc] = row

    doc = {
        "kind": "maritime_eval_summary",
        "n_expected": len(units), "n_present": len(present),
        "missing": [{"path": u["path"], "tier": u["tier"]} for u in missing],
        "units_by_tier": {t: sum(u["tier"] == t for u in present) for t in ("T1", "T3a",
                                                                               "T3b")},
        "bootstrap": {**RES, "block_seconds": BLOCK_S},
        "protocol": {"frame_rate": "SMD 30 fps (ffprobe); LaRS assumed 30 fps; flow in "
                                   "px per frame interval at 640x360 (LaRS stretched)",
                     "warmup_windows": em.WARMUP},
        "teacher": teacher,
        "entries": entries,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{len(present)}/{len(units)} units present, {len(entries)} entries -> {OUT}")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
