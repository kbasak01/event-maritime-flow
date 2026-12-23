"""Render results/TABLES.md from the result files.

    python scripts/make_tables.py [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evflow.eval import study, study_maritime

REPO = Path(__file__).resolve().parents[1]
DIGITS = {"outlier_pct": 2, "npe_1": 2, "npe_3": 2, "ae_deg": 2, "teacher_npe_3": 1}
LABEL = {"epe": "EPE (px)", "outlier_pct": "Outliers (%)", "npe_1": "1PE (%)", "npe_3": "3PE (%)",
         "ae_deg": "AE (deg)"}
DSEC_NOTE = {"eraft_dsec": "eraft_dsec (trained on DSEC sequences)"}


def load(rel: str) -> dict:
    return json.loads((REPO / rel).read_text())


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
            + ["| " + " | ".join(r) + " |" for r in rows] + [""])


def num(v: float, metric: str = "epe") -> str:
    return f"{v:.{DIGITS.get(metric, 3)}f}"


def interval(mean, ci, seed_range=None, metric: str = "epe") -> str:
    s = f"{num(mean, metric)} [{num(ci[0], metric)}, {num(ci[1], metric)}]"
    if seed_range:
        s += f" r [{num(seed_range[0], metric)}, {num(seed_range[1], metric)}]"
    return s


def small(v: float) -> str:
    """3 decimals, 4 for values that would print as 0.000."""
    return f"{v:.4f}" if v != 0 and abs(v) < 0.0005 else f"{v:.3f}"


class Study:
    def __init__(self) -> None:
        agg, paired = load("results/eval/aggregate.json"), load("results/eval/paired.json")
        self.trained = {(e["tier"], e["arm"], e["representation"], e["dataset"], e["sequence"],
                    e.get("dt")): e for e in agg["entries"]}
        self.units = {(u["tier"], u["arm"], u["representation"], u["dataset"], u["sequence"],
                       u["dt"]): u for u in agg["units"]}
        self.pairs = {(e["table"], e["tier"], e["comparison"], e["sequence"], e["dt"]): e
                      for e in paired["entries"]}

    def cell(self, tier: str, arm: str, ds: str, seq: str, dt, metric: str) -> tuple[str, int]:
        if arm in study.CORE_ARMS + study.SELFSUP_ARMS:
            e = self.trained[(tier, arm, study.MAIN_REP, ds, seq, dt)]
            rng = e["seed_range"][metric] if len(e["seeds"]) > 1 else None
            return interval(e["metrics"][metric], e["ci95"][metric], rng, metric), e[
                "n_windows"][metric]
        rep = study.MAIN_REP if arm in study_maritime.MARITIME_ARMS else None
        return self.unit(tier, arm, rep, ds, seq, dt, metric)

    def unit(self, tier, arm, rep, ds, seq, dt, metric="epe") -> tuple[str, int]:
        u = self.units[(tier, arm, rep, ds, seq, dt)]
        return interval(u["metrics"][metric], u["ci95"][metric], None, metric), u["n_windows"]


def arm_table(st: Study, tier: str, ds: str, seqs, dt, metric: str, arms) -> list[str]:
    rows, ns = [], {s: set() for s in seqs}
    for arm in arms:
        row = [DSEC_NOTE.get(arm, arm)]
        for s in seqs:
            text, n = st.cell(tier, arm, ds, s, dt, metric)
            row.append(text)
            ns[s].add(n)
        rows.append(row)
    return table(["arm"] + [f"{s} (n={min(ns[s])})" for s in seqs], rows)


def pair_table(st: Study, name: str, tier: str, dt, comps) -> list[str]:
    seqs = study.MVSEC_SEQS
    rows, ns = [], {s: set() for s in seqs}
    for comp, label in comps:
        row = [label]
        for s in (*seqs, "pooled"):
            e = st.pairs[(name, tier, comp, s, dt)]
            if s in ns:
                ns[s].add(e["n_windows"][s])
            if e["estimate"] is None:
                row.append("- (1)")
                continue
            text = f"{small(e['estimate'])} [{small(e['ci95'][0])}, {small(e['ci95'][1])}]"
            rng = (e.get("seed_pairings") or {}).get("range")
            if rng:
                text += f" r [{small(rng[0])}, {small(rng[1])}]"
            row.append(text + (" (2)" if e.get("seed_unstable") else ""))
        rows.append(row)
    return table(["comparison"] + [f"{s} (n={min(ns[s])})" for s in seqs] + ["mean of 4"], rows)


def mvsec_part(st: Study) -> list[str]:
    arms = study.MVSEC_ARMS
    L = ["## MVSEC, real test events", ""]
    for dt in study.DTS:
        for metric in ("epe", "outlier_pct"):
            L += [f"**{LABEL[metric]}, dt = {dt}**", ""]
            L += arm_table(st, "T1", "mvsec", study.MVSEC_SEQS, dt, metric,
                           ("zero_flow", "cm_baseline", "eraft_mvsec20", *arms))
    L += ["## MVSEC, v2e test events", "",
          "Same windows and ground truth; the events are simulated from the camera's frames.", ""]
    for dt in study.DTS:
        for metric in ("epe", "outlier_pct"):
            L += [f"**{LABEL[metric]}, dt = {dt}**", ""]
            L += arm_table(st, "T2", "mvsec", study.MVSEC_SEQS, dt, metric, ("zero_flow", *arms))

    comps = [("gap_v2e_fixed_sup", "v2e_fixed_sup - real_sup"),
             ("gap_v2e_rand_sup", "v2e_rand_sup - real_sup"),
             ("closure_v2e_rand_sup", "closure by randomisation"),
             ("gap_selfsup", "v2e_selfsup - real_selfsup")]
    L += ["## Simulator gap", "",
          "EPE of the v2e-trained arm minus the real-trained arm on the same windows, in px; "
          "positive means v2e training is worse. Closure = 1 - gap(v2e_rand_sup) / "
          "gap(v2e_fixed_sup). `r` is the range over all pairings of single seeds.", ""]
    for tier, events in (("T1", "real"), ("T2", "v2e")):
        for dt in study.DTS:
            L += [f"**{events} test events, dt = {dt}**", ""]
            L += pair_table(st, "simulator_gap", tier, dt, comps)
    L += ["(1) undefined: the interval of the v2e_fixed_sup gap includes 0 or lies below it  ",
          "(2) the v2e_fixed_sup gap is not positive for some pair of seeds; `r` covers the "
          "other pairs", "",
          "At dt = 1 on the indoor sequences the supervised arms are at or near the zero-flow "
          "EPE, so negative gaps there do not show that v2e training is better.", "",
          "**EPE on v2e minus EPE on real test events, same model**", ""]
    comps = [(f"t2_minus_t1_{a}", a) for a in (*arms, "zero_flow")]
    for dt in study.DTS:
        L += [f"dt = {dt}", ""] + pair_table(st, "v2e_vs_real_events", "T2", dt, comps)

    L += ["## Input representation (real test events, seed 1337)", ""]
    for dt in study.DTS:
        rows = [[a, r] + [st.unit("T1", a, r, "mvsec", s, dt)[0] for s in study.MVSEC_SEQS]
                for r in study.ABLATION_REPS for a in study.ABLATION_ARMS]
        L += [f"**EPE (px), dt = {dt}**", ""]
        L += table(["arm", "representation", *study.MVSEC_SEQS], rows)
        L += [f"**v2e_fixed_sup - real_sup, dt = {dt}**", ""]
        L += pair_table(st, "representation", "T1", dt,
                        [(f"gap_v2e_fixed_sup_{r}", r) for r in study.ABLATION_REPS])
    return L


def dsec_part(st: Study) -> list[str]:
    L = ["## DSEC-Flow, zero-shot", "",
         "Networks trained on MVSEC at 346x260, applied unchanged to 640x480 and 100 ms windows.",
         ""]
    for metric in ("epe", "npe_1", "npe_3", "ae_deg"):
        L += [f"**{LABEL[metric]}**", ""]
        L += arm_table(st, "T1", "dsec", study.DSEC_SEQS, None, metric,
                       ("zero_flow", "cm_baseline", "eraft_dsec", *study.MVSEC_ARMS))
    return L


MARITIME_COLS = (("smd_test", "all", "SMD test (3 videos)"),
                 ("lars_eval_kf", "all", "LaRS keyframes"), ("lars_eval_kf", "water", "water"),
                 ("lars_eval_kf", "sky", "sky"), ("lars_eval_kf", "obstacle", "obstacle"),
                 ("lars_eval_all", "all", "LaRS all windows"))


def maritime_part(st: Study) -> list[str]:
    L = ["## Maritime arms on MVSEC, real test events", "",
         "Trained on v2e events from SMD and LaRS, never on MVSEC; the epoch was selected on the "
         "MVSEC tune slice.", ""]
    for dt in study.DTS:
        L += [f"**EPE (px), dt = {dt}**", ""]
        L += arm_table(st, "T1", "mvsec", study.MVSEC_SEQS, dt, "epe",
                       ("zero_flow", "v2e_fixed_sup", "v2e_selfsup",
                        *study_maritime.MARITIME_ARMS))
    doc = load("results/eval_maritime/summary.json")
    ent = {(e["arm"], e["unit"], e["slice"], e["metric"]): e for e in doc["entries"]}
    heads = [c[2] for c in MARITIME_COLS]
    L += ["## Maritime events (v2e from SMD and LaRS video)", "",
          "No ground-truth flow exists for these videos. Teacher-EPE is the agreement with RAFT on "
          "the source frames; FWL and RSAT measure how sharply the flow aligns the events. "
          "Neither is accuracy. RAFT itself is unreliable on water and glint. "
          "Flow is in px per frame interval at 640x360; the LaRS frame rate "
          "is assumed to be 30 fps. LaRS intervals resample clips.", ""]
    rows = []
    for key, label in (("teacher_mask_coverage", "consistent teacher pixels / pixels"),
                       ("events_px_fraction", "pixels with events / pixels"),
                       ("mean_slice_px_fraction", "class pixels / frame pixels")):
        rows.append([label] + [num(doc["teacher"][u][s][key]) for u, s, _ in MARITIME_COLS])
    L += table(["coverage", *heads], rows)
    arms = ("zero_flow", "cm_baseline", "eraft_dsec", *study.MVSEC_ARMS,
            *study_maritime.MARITIME_ARMS)
    for metric, label in (("teacher_epe", "Teacher-EPE (px per frame interval)"),
                          ("teacher_npe_3", "Pixels with teacher-EPE > 3 px (%)"),
                          ("fwl", "FWL (higher is better)"),
                          ("rsat", "RSAT, ratio of squared average timestamps (lower is better)")):
        rows = []
        for arm in arms:
            cells = [ent[(arm, u, s, metric)] for u, s, _ in MARITIME_COLS]
            rows.append([arm] + [interval(e["mean"], e["ci95"], e["seed_range"], metric)
                                 for e in cells])
        rows.append(["n windows"] + [str(ent[("zero_flow", u, s, metric)]["n_windows"])
                                     for u, s, _ in MARITIME_COLS])
        L += [f"**{label}**", ""] + table(["arm", *heads], rows)
    L += ["maritime_teacher is trained against this teacher; maritime_selfsup and cm_baseline "
          "optimise an objective close to FWL and RSAT.", ""]
    return L


def clutter_part() -> list[str]:
    c = load("results/maritime/clutter.json")
    L = ["## Sea clutter (v2e events from LaRS)", "",
         f"Keyframe windows of {c['n_clips']} clips at three contrast thresholds. Enrichment = "
         "event share / pixel share.", ""]

    def cc(v):
        return f"{v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
    keys = ("event_share", "pixel_share", "enrichment", "events_per_px")
    rows = [[f"x{d['ct_multiplier']:g}", cls, *(cc(d["pooled"][cls][k]) for k in keys)]
            for d in c["by_ct"].values() for cls in study_maritime.CLASS_SLICES]
    L += table(["threshold", "class", "event share", "pixel share", "enrichment",
                "events / px / frame interval"], rows)
    rows = []
    for name, a in c["attributes_ct100"].items():
        rho = a.get("spearman_water_enrichment")
        levels = "; ".join(f"{lv}: n={v['n']}" + (
            f", {v['water_enrichment']:.2f}" if v.get("reported", True) else "")
            for lv, v in a["levels"].items())
        rows.append([name, levels, "-" if not rho or rho.get("rho") is None else
                     f"{rho['rho']:.2f} [{rho['ci95'][0]:.2f}, {rho['ci95'][1]:.2f}]"])
    L += ["**Mean per-clip water enrichment by scene attribute (threshold x1)**", ""]
    return L + table(["attribute", "levels (clips, enrichment)", "Spearman rho"], rows)


def parity_part() -> list[str]:
    doc = load("results/onnx_parity.json")
    tol = doc["tolerances"]
    L = ["## ONNX parity", "",
         f"Flow difference to PyTorch fp32 on {doc['units'][0]['n_windows']} real MVSEC test "
         f"windows (dt = 1). Tolerances: fp32 {tol['fp32_max_px']} px, fp16 "
         f"{tol['fp16_max_px']} px, EPE change {tol['epe_change_px']} px.", ""]
    rows = []
    for u in doc["units"]:
        for label, r in u["providers"].items():
            m = r["metrics"]
            rows.append([u["run_id"], label, f"{m['max_px']:.2e}", f"{m['max_px_masked']:.2e}",
                         f"{m['epe_change_px']:.2e}", "pass" if r["passed"] else "fail"])
        for label, r in u["diagnostics"].items():
            m = r["metrics"]
            rows.append([u["run_id"], label, f"{m['max_px']:.2e}", f"{m['max_px_masked']:.2e}",
                         f"{m['epe_change_px']:.2e}", "not tested"])
    return L + table(["run", "backend", "max difference (px)", "max in evaluation mask (px)",
                      "EPE change (px)", "within tolerance"], rows)


def latency_part() -> list[str]:
    doc = load("results/latency.json")
    meth = doc["methodology"]

    def ms(p):
        return [f"{p[k]:.3f}" for k in ("p50_ms", "p90_ms", "p99_ms", "max_ms")]
    gpu = doc["environment"]["ort_process"]["gpu"]["name"]
    L = ["## Latency", "",
         f"{gpu}, batch 1, {meth['warmup']} warm-up and {meth['timed']} timed iterations, ms.", "",
         "**Voxel grid on the GPU**", ""]
    rows = [[str(r["events"]), f"{r['width']}x{r['height']}", *ms(r["build"]),
             f"{r['events_h2d']['p50_ms']:.3f}"] for r in doc["representation_build"]]
    L += table(["events", "frame", "p50", "p90", "p99", "max", "event upload p50"], rows)
    rows = []
    for r in doc["network"]:
        rows.append([f"{r['width']}x{r['height']}", r["backend"], *ms(r["compute"]),
                     f"{r['h2d']['p50_ms']:.3f} / {r['d2h']['p50_ms']:.3f}" if "h2d" in r else "-",
                     f"{r['trt_engine_build_cold_s']:.1f}" if "trt_engine_build_cold_s" in r
                     else "-"])
    L += ["**Network**", ""]
    L += table(["input", "backend", "p50", "p90", "p99", "max", "upload / download p50",
                "TensorRT build (s)"], rows)
    rows = [[str(r["events"]), r["backend"], r["how"], *ms(r["total"])]
            for r in doc["end_to_end"]]
    L += ["**Events to flow, 346x260**", "",
          "ONNX Runtime rows are composed from stages timed in two processes and include an extra "
          "voxel download and upload.", ""]
    return L + table(["events", "backend", "measured", "p50", "p90", "p99", "max"], rows)


def render() -> str:
    st = Study()
    L = ["# Results", "", "Written by `scripts/make_tables.py`.", "",
         "Values are means over windows with a 95% bootstrap interval over windows (1 s moving "
         "blocks, 1000 resamples). `r` is the range over training seeds: real_sup, v2e_fixed_sup "
         "and v2e_rand_sup have three seeds, all other arms one. The intervals do not include the "
         "variation between seeds. EPE is in px over the window; dt is the window length in frame "
         "intervals.", ""]
    L += mvsec_part(st) + dsec_part(st) + maritime_part(st) + clutter_part()
    L += parity_part() + latency_part()
    return "\n".join(L).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "results" / "TABLES.md")
    args = ap.parse_args(argv)
    args.out.write_text(render())
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
