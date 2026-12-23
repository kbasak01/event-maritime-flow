"""Statistics and timing of v2e events against the real events of the same windows.

Both streams are cut to the windows a corpus unit owns, warm-up excluded.
"""

from __future__ import annotations

import numpy as np

from evflow.sim import stats as S

LAG_FRACTIONS = (-0.5, -0.25, 0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0)


def owned_window_starts(unit: dict, dt: int = 1) -> np.ndarray:
    """Window starts k of a unit used for statistics: owned, after warm-up, k + dt in the unit."""
    k0 = max(int(unit["owned_window_starts"][0]), int(unit["stats_from_window"]))
    k1 = min(int(unit["owned_window_starts"][1]), int(unit["aps"][1]) - dt)
    return np.arange(k0, k1 + 1, dtype=np.int64)


def windows(aps_us: np.ndarray, starts: np.ndarray, dt: int = 1) -> np.ndarray:
    return np.stack([aps_us[starts], aps_us[starts + dt]], 1).astype(np.int64)


def blocks(span: tuple[int, int], block_us: int) -> np.ndarray:
    """Fixed blocks tiling ``span`` (last partial block dropped)."""
    starts = np.arange(span[0], span[1] - block_us + 1, block_us, dtype=np.int64)
    return np.stack([starts, starts + block_us], 1)


def restrict(e: dict, t0: int, t1: int) -> dict:
    a, b = np.searchsorted(e["t"], [t0, t1], side="left")
    return {k: e[k][a:b] for k in ("t", "x", "y", "p")}


def unit_stats(real: dict, syn: dict, aps_us: np.ndarray, unit: dict, block_us: int,
               width: int, height: int) -> dict:
    """Statistics of one unit for both streams over identical windows and blocks."""
    k = owned_window_starts(unit)
    wins = windows(aps_us, k)
    span = (int(wins[0, 0]), int(wins[-1, 1]))
    blk = blocks(span, block_us)
    out = {"n_windows": len(wins), "n_blocks": len(blk), "span_us": list(span)}
    for name, e in (("real", real), ("v2e", syn)):
        out[name] = S.slice_stats(restrict(e, *span), wins, blk, width, height)
    return out


def pool(units: list[dict]) -> dict:
    """Add histograms, counts and sample-weighted means over unit_stats results."""
    out = {"n_windows": sum(u["n_windows"] for u in units),
           "n_blocks": sum(u["n_blocks"] for u in units)}
    for name in ("real", "v2e"):
        hist = {k: np.sum([u[name]["hist"][k] for u in units], 0).astype(np.int64)
                for k in S.STATS}
        n = {k: int(sum(u[name]["n_samples"][k] for u in units)) for k in S.STATS}
        mean = {}
        for k in S.STATS:
            num = sum(u[name]["mean"][k] * u[name]["n_samples"][k] for u in units
                      if u[name]["mean"][k] is not None)
            mean[k] = float(num / n[k]) if n[k] else None
        span_s = sum((u["span_us"][1] - u["span_us"][0]) / 1e6 for u in units)
        n_ev = int(sum(u[name]["n_events"] for u in units))
        out[name] = {"hist": hist, "n_samples": n, "mean": mean, "n_events": n_ev,
                     "events_per_s": n_ev / span_s if span_s else None}
    out["span_s"] = round(sum((u["span_us"][1] - u["span_us"][0]) / 1e6 for u in units), 4)
    return out


def distances(pooled: dict) -> dict:
    """Wasserstein-1 distance per statistic, raw and divided by the real std."""
    raw, norm = {}, {}
    for k in S.STATS:
        hr, hs = pooled["real"]["hist"][k], pooled["v2e"]["hist"][k]
        e = S.EDGES[k]
        raw[k] = S.w1_hist(hr, hs, e)
        norm[k] = raw[k] / max(S.hist_std(hr, e), float(e[1] - e[0]))
    return {"w1": raw, "w1_normalised": norm,
            "mean_w1_normalised": float(np.mean(list(norm.values())))}


def unit_lag_ncc(real: dict, syn: dict, aps_us: np.ndarray, unit: dict, width: int,
                 height: int, blur_sigma: float,
                 fractions=LAG_FRACTIONS) -> dict[float, np.ndarray]:
    """Per-window NCC with the v2e window delayed by a fraction of the APS interval (positive =
    later). The peak gives the lag of v2e against the real events."""
    k = owned_window_starts(unit)
    k = k[k + 2 <= int(unit["aps"][1])]                 # room for a delay of up to one frame
    wins = windows(aps_us, k)
    dt = wins[:, 1] - wins[:, 0]
    return {f: S.count_ncc(real, syn, wins, width, height, blur_sigma,
                           syn_wins=wins + np.round(f * dt).astype(np.int64)[:, None])
            for f in fractions}


def lag_summary(values: dict[float, list[np.ndarray]]) -> dict:
    """Median NCC per lag fraction, pooled over units, and the lag of the peak."""
    med = {f: float(np.nanmedian(np.concatenate(v))) for f, v in values.items()}
    peak = max(med, key=lambda f: (med[f], -abs(f)))
    return {"fractions_of_aps_interval": list(med), "median_ncc": list(med.values()),
            "peak_lag_frames": peak, "ncc_at_zero": med.get(0.0)}
