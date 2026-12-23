"""Which models are evaluated on which maritime units, and where the results are stored.

    python -m evflow.eval.study_maritime [runs/train]   # print the evaluation commands
"""

from __future__ import annotations

import json
from pathlib import Path

from evflow.eval import study

REPO = Path(__file__).resolve().parents[3]

MARITIME_ARMS = ("maritime_selfsup", "maritime_teacher")
MARITIME_SEED = 1337
BASELINES = {"zero_flow": ("zero", "zero_flow"), "cm_baseline": ("cm", "contrast_max"),
             "eraft_dsec": ("eraft", "eraft")}
TIERS = ("T3a", "T3b")
LARS_SEQS = ("lars_eval_kf", "lars_eval_all")
CLASS_SLICES = ("water", "sky", "obstacle")


def smd_videos(repo: Path = REPO) -> list[str]:
    return list(json.loads((repo / "splits/smd_test.json").read_text())["videos"])


def t3_units(repo: Path = REPO) -> list[tuple[str, str]]:
    return [("smd", v) for v in smd_videos(repo)] + [("lars", s) for s in LARS_SEQS]


def seed_dir(seed) -> str:
    return "none" if seed is None else str(seed)


def t3_path(arm: str, seed, dataset: str, sequence: str, tier: str) -> str:
    return f"results/eval_maritime/{arm}/{seed_dir(seed)}/{dataset}_{sequence}_{tier}.json"


def maritime_runs() -> list[dict]:
    return [{"run_id": f"{a}_{study.MAIN_REP}_s{MARITIME_SEED}", "arm": a,
             "representation": study.MAIN_REP, "seed": MARITIME_SEED} for a in MARITIME_ARMS]


def models(repo: Path = REPO) -> list[dict]:
    """Baselines, the voxel5 MVSEC runs and the maritime runs."""
    out = [{"arm": a, "seed": (0 if a == "cm_baseline" else None), "kind": k, "model": m,
            "run_id": None} for a, (k, m) in BASELINES.items()]
    for r in study.trained_runs() + maritime_runs():
        if r["representation"] == study.MAIN_REP:
            out.append({"arm": r["arm"], "seed": int(r["seed"]), "kind": "network",
                        "model": "evflownet", "run_id": r["run_id"]})
    return out


def expected_units(repo: Path = REPO) -> list[dict]:
    out = []
    for m in models(repo):
        for ds, seq in t3_units(repo):
            for tier in TIERS:
                out.append({**m, "tier": tier, "dataset": ds, "sequence": seq,
                            "path": t3_path(m["arm"], m["seed"], ds, seq, tier)})
    for r in maritime_runs():
        for s in study.MVSEC_SEQS:
            for dt in study.DTS:
                out.append({"arm": r["arm"], "seed": int(r["seed"]), "kind": "network",
                            "model": "evflownet", "run_id": r["run_id"], "tier": "T1",
                            "dataset": "mvsec", "sequence": s, "dt": dt,
                            "path": study.network_path(r["arm"], int(r["seed"]),
                                                  study.stem("mvsec", s, dt))})
    return out


def commands(repo: Path = REPO, runs_root: str = "runs/train") -> list[str]:
    """One command per (model, unit), then the MVSEC units of the maritime runs."""
    out = []
    for m in models(repo):
        for ds, seq in t3_units(repo):
            a = (f"--model m1 --run-dir {runs_root}/{m['run_id']}" if m["kind"] == "network"
                 else f"--model {m['kind']}")
            out.append(f"scripts/run_eval_maritime.py {a} --dataset {ds} --sequence {seq}")
    for r in maritime_runs():
        for s in study.MVSEC_SEQS:
            for dt in study.DTS:
                out.append(f"scripts/run_eval.py --run-dir {runs_root}/{r['run_id']} "
                           f"--dataset mvsec --sequence {s} --dt {dt}")
    return out


if __name__ == "__main__":
    import sys
    for c in commands(runs_root=sys.argv[1] if len(sys.argv) > 1 else "runs/train"):
        print(c)
