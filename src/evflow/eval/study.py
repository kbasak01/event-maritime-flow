"""Which models are evaluated on which MVSEC and DSEC units, and where the results are stored.

``tier`` in the result files says what a number is measured against:
    T1   real events, ground-truth flow
    T2   v2e events simulated from the same camera's frames, the same ground truth
    T3a  maritime v2e events, agreement with a RAFT teacher (no ground truth)
    T3b  maritime v2e events, self-consistency only (no ground truth)
"""

from __future__ import annotations

MVSEC_SEQS = ("indoor_flying1", "indoor_flying2", "indoor_flying3", "outdoor_day1")
DTS = (1, 4)
DSEC_SEQS = ("thun_00_a", "zurich_city_02_a", "zurich_city_11_a")

CORE_ARMS = ("real_sup", "v2e_fixed_sup", "v2e_rand_sup")      # 3 seeds each
CORE_SEEDS = (1337, 2026, 7)
SELFSUP_ARMS = ("real_selfsup", "v2e_selfsup")                 # 1 seed
MVSEC_ARMS = CORE_ARMS + SELFSUP_ARMS
MAIN_REP = "voxel5"
ABLATION_REPS = ("voxel5", "voxel15", "timesurface", "count")
ABLATION_ARMS = ("real_sup", "v2e_fixed_sup")
ABLATION_SEED = 1337

BASELINE_MODEL = {"zero_flow": "zero_flow", "cm_baseline": "contrast_max", "eraft_mvsec20": "eraft",
                  "eraft_dsec": "eraft"}


def expected_seeds(arm: str, rep: str) -> tuple[int, ...]:
    return CORE_SEEDS if arm in CORE_ARMS and rep == MAIN_REP else (ABLATION_SEED,)


def stem(dataset: str, sequence: str, dt: int | None = None, *, rep: str = MAIN_REP,
         events: str = "real") -> str:
    tag = f"dt{dt}" if dataset == "mvsec" else "100ms"
    return (f"{dataset}_{sequence}_{tag}" + ("" if rep == MAIN_REP else f"_{rep}")
            + ("_v2e" if events == "v2e" else ""))


def network_path(arm: str, seed: int, st: str) -> str:
    return f"results/eval/{arm}/{seed}/{st}.json"


def baseline_path(arm: str, st: str) -> str:
    return f"results/baselines/{arm}/{st}.json"


def trained_runs() -> list[dict]:
    """The 17 MVSEC training runs."""
    runs = [(a, MAIN_REP, s) for a in CORE_ARMS for s in CORE_SEEDS]
    runs += [(a, MAIN_REP, ABLATION_SEED) for a in SELFSUP_ARMS]
    runs += [(a, r, ABLATION_SEED) for r in ABLATION_REPS if r != MAIN_REP for a in ABLATION_ARMS]
    return [{"run_id": f"{a}_{r}_s{s}", "arm": a, "representation": r, "seed": s}
            for a, r, s in runs]


def expected_units(runs: list[dict]) -> list[dict]:
    """Every evaluation unit with its tier and JSON path."""
    out = []
    mvsec = [(s, dt) for s in MVSEC_SEQS for dt in DTS]
    for r in runs:
        arm, seed, rep = r["arm"], int(r["seed"]), r["representation"]
        units = [("T1", "mvsec", s, dt, "real") for s, dt in mvsec]
        if rep == MAIN_REP:
            units += [("T1", "dsec", s, None, "real") for s in DSEC_SEQS]
            units += [("T2", "mvsec", s, dt, "v2e") for s, dt in mvsec]
        for tier, ds, s, dt, ev in units:
            out.append({"kind": "network", "tier": tier, "arm": arm, "seed": seed,
                        "representation": rep, "dataset": ds, "sequence": s, "dt": dt,
                        "events": ev, "path": network_path(arm, seed, stem(ds, s, dt, rep=rep,
                                                                          events=ev))})
    for arm in ("zero_flow", "cm_baseline", "eraft_mvsec20"):
        for s, dt in mvsec:
            out.append({"kind": "baseline", "tier": "T1", "arm": arm, "dataset": "mvsec",
                        "sequence": s, "dt": dt, "events": "real",
                        "path": baseline_path(arm, stem("mvsec", s, dt))})
    for arm in ("zero_flow", "cm_baseline", "eraft_dsec"):
        for s in DSEC_SEQS:
            out.append({"kind": "baseline", "tier": "T1", "arm": arm, "dataset": "dsec",
                        "sequence": s, "dt": None, "events": "real",
                        "path": baseline_path(arm, stem("dsec", s))})
    for s, dt in mvsec:
        out.append({"kind": "baseline", "tier": "T2", "arm": "zero_flow", "dataset": "mvsec",
                    "sequence": s, "dt": dt, "events": "v2e",
                    "path": baseline_path("zero_flow", stem("mvsec", s, dt, events="v2e"))})
    return out
