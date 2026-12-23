"""Sea-clutter study: v2e events per LaRS class at three contrast thresholds.

    python scripts/run_clutter.py

Uses the keyframe windows of the 40 evaluation clips; writes results/maritime/clutter.json. CPU
only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from evflow.io import lars as lars_io
from evflow.io.frames import frame_times_us
from evflow.maritime import clutter
from evflow.sim import maritime_corpus as mc
from evflow.train.data import EventArrays

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "maritime" / "clutter.json"
SIZE = (640, 360)


def main() -> int:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    paths = yaml.safe_load((REPO / "configs/paths.local.yaml").read_text())
    cfg = yaml.safe_load((REPO / "configs/v2e_corpus_maritime.yaml").read_text())
    plan = mc.load_plan(paths)
    root = mc.out_root(paths)
    variants = sorted(float(m) for m in cfg["ct_variants"])
    attrs_all = lars_io.load_attributes(paths["lars"]["root"], "val")
    by_ct, clip_rows = {}, {}
    order: list[str] | None = None
    for m in variants:
        corpus = f"lars_eval_{mc.ct_tag(m)}"
        units = [u for u in plan["units"] if u["corpus"] == corpus]
        if order is None:
            order = [u["clip"] for u in units]
        elif [u["clip"] for u in units] != order:
            raise SystemExit(f"{corpus}: clips differ from the other CT variants")
        clips, rows = [], []
        for u in units:
            if u["split"] != "lars_eval":
                raise SystemExit(f"{u['key']}: not a lars_eval unit")
            man = json.loads((root / corpus / f"{u['name']}.json").read_text())
            ft = frame_times_us(int(u["n_frames"]), float(man["input_frame_rate"]),
                                int(man["conversion"]["t_offset_us"]))
            ks = [j - 1 for j in u["keyframes_local"]]
            arr = EventArrays.from_store(root / corpus / f"{u['name']}.h5", int(ft[min(ks)]),
                                         int(ft[max(ks) + 1]), known_end_us=int(ft[-1]))
            counts = []
            for kf, k in zip(u["keyframes"], ks, strict=True):
                ev = arr.window(int(ft[k]), int(ft[k + 1]))
                masks = lars_io.class_masks(lars_io.semantic_mask(
                    paths["lars"]["root"], u["subset"], kf, size=SIZE))
                counts.append(clutter.window_class_counts(ev["x"], ev["y"], masks))
            st = clutter.clip_stats(counts)
            st.update(clip=u["clip"], keyframes=u["keyframes"], n_windows=len(counts),
                      end_clamped_us=arr.end_clamped_us)
            clips.append(st)
            rows.append({"clip": u["clip"], "n_events": st["n_events"],
                         **{c: st["classes"][c] for c in lars_io.CLASSES}})
        by_ct[mc.ct_tag(m)] = {"ct_multiplier": m, "corpus": corpus,
                               "pos_neg_thres": float(units[0]["overrides"].get(
                                   "--pos_thres", 0)) or None,
                               "n_clips": len(clips), "pooled": clutter.pooled(clips)}
        clip_rows[mc.ct_tag(m)] = (clips, rows)

    base_clips = clip_rows[mc.ct_tag(1.0)][0]
    attrs = []
    for c in base_clips:
        kf = c["keyframes"][0]
        attrs.append(attrs_all[kf])
    breakdown = clutter.attribute_breakdown(base_clips, attrs)
    ct_ratio = {}
    for c in lars_io.CLASSES:
        e = {t: np.array([r["classes"][c]["events_per_px"] for r in clip_rows[t][0]])
             for t in clip_rows}
        ok = np.isfinite(e["ct100"]) & (e["ct100"] > 0)   # clips with class events at x1.0
        ct_ratio[c] = {f"{t}_over_ct100": float(np.median(e[t][ok] / e["ct100"][ok]))
                       for t in e if t != "ct100"}
        ct_ratio[c]["n_clips"] = int(ok.sum())
    doc = {
        "kind": "clutter_study", "tier": "T3b",
        "protocol": {"windows": "keyframe window (keyframe - 1 -> keyframe), one frame interval",
                     "labels": "LaRS keyframe semantic mask, nearest-resized to 640x360; "
                               "ignore px count in totals, in no class",
                     "shares": "event_share = class events / all events; pixel_share = class "
                               "px / all px; enrichment = event_share / pixel_share; "
                               "events_per_px per frame interval",
                     "pooled": "events and pixels summed over clips; 95 % CI = cluster "
                               "bootstrap over clips, 1000 resamples, seed 0",
                     "attributes": "LaRS image_annotations.json of the (first) keyframe; "
                                   f"levels with n < {clutter.MIN_N} clips not reported; "
                                   "Spearman rho with clip-bootstrap CI at CT x1.0",
                     "ct_variants": variants},
        "n_clips": len(base_clips),
        "by_ct": by_ct,
        "events_per_px_ratio_vs_ct100_median_over_clips": ct_ratio,
        "attributes_ct100": breakdown,
        "clips_ct100": clip_rows["ct100"][1],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    w = by_ct["ct100"]["pooled"]["water"]
    print(f"clutter: {len(base_clips)} clips; water event share {w['event_share']['mean']:.3f} "
          f"vs pixel share {w['pixel_share']['mean']:.3f} at CT x1.0 -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
