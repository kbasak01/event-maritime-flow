"""Moving-block bootstrap intervals over evaluation windows (Kuensch, 1989).

A resample joins blocks of consecutive windows (1 s long), because neighbouring windows share scene
content. Paired statistics use the same window indices for every series. Pooled statistics resample
each sequence independently.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

Stat = Callable[[Mapping[str, np.ndarray]], np.ndarray | float]


def block_length(window_starts_us: np.ndarray, block_seconds: float) -> int:
    """Windows per block: ``block_seconds`` over the median start-to-start stride, >= 1."""
    t = np.asarray(window_starts_us, np.int64)
    if t.size < 2:
        return 1
    stride_us = float(np.median(np.diff(t)))
    if stride_us <= 0:
        raise ValueError("window starts must be increasing")
    return max(1, int(round(block_seconds * 1e6 / stride_us)))


def _draw(rng: np.random.Generator, n: int, block: int, resamples: int) -> np.ndarray:
    L = min(max(1, int(block)), n)
    k = math.ceil(n / L)
    starts = rng.integers(0, n - L + 1, size=(resamples, k))
    return (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(resamples, -1)[:, :n]


def block_indices(n: int, *, block: int, resamples: int = 1000, seed: int = 0) -> np.ndarray:
    """(resamples, n) window indices of the moving-block bootstrap."""
    if n <= 0:
        raise ValueError("n must be positive")
    return _draw(np.random.default_rng(seed), n, block, resamples)


def _interval(samples: np.ndarray, ci: float) -> tuple[float, float]:
    a = (1.0 - ci) / 2.0
    lo, hi = np.quantile(samples, [a, 1.0 - a])
    return float(lo), float(hi)


def moving_block_ci(values: np.ndarray, *, block: int, resamples: int = 1000, ci: float = 0.95,
                    seed: int = 0) -> tuple[float, float]:
    """Percentile interval of the mean of ``values`` (1-D, finite)."""
    v = np.asarray(values, np.float64)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("values must be a non-empty 1-D array")
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite (drop skipped windows first)")
    idx = block_indices(v.size, block=block, resamples=resamples, seed=seed)
    return _interval(v[idx].mean(axis=1), ci)


def _check_series(series: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    s = {k: np.asarray(v, np.float64) for k, v in series.items()}
    sizes = {v.shape for v in s.values()}
    if not s or len(sizes) != 1 or next(iter(sizes))[0] == 0 or len(next(iter(sizes))) != 1:
        raise ValueError("series must be non-empty 1-D arrays of one length (paired windows)")
    if not all(np.all(np.isfinite(v)) for v in s.values()):
        raise ValueError("series must be finite (keep windows scored in every series)")
    return s


def paired_block_ci(series: Mapping[str, np.ndarray], stat: Stat, *, block: int,
                    resamples: int = 1000, ci: float = 0.95,
                    seed: int = 0) -> tuple[float, float, float]:
    """(point, lo, hi) of ``stat`` under a paired moving-block bootstrap.

    ``stat`` maps a dict of arrays whose last axis is the window axis to the statistic."""
    s = _check_series(series)
    n = next(iter(s.values())).size
    idx = block_indices(n, block=block, resamples=resamples, seed=seed)
    point = np.asarray(stat(s), np.float64).item()
    lo, hi = _interval(np.asarray(stat({k: v[idx] for k, v in s.items()}), np.float64), ci)
    return point, lo, hi


def stratified_paired_ci(strata: Sequence[Mapping[str, np.ndarray]],
                         stat: Callable[[list[Mapping[str, np.ndarray]]], np.ndarray | float], *,
                         blocks: Sequence[int], resamples: int = 1000, ci: float = 0.95,
                         seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap over several sequences, each resampled with its own block length.
    ``stat`` receives the list of per-sequence dicts."""
    if len(strata) != len(blocks) or not strata:
        raise ValueError("one block length per stratum, at least one stratum")
    checked = [_check_series(s) for s in strata]
    rng = np.random.default_rng(seed)
    resampled = []
    for s, b in zip(checked, blocks, strict=True):
        idx = _draw(rng, next(iter(s.values())).size, b, resamples)
        resampled.append({k: v[idx] for k, v in s.items()})
    point = np.asarray(stat(checked), np.float64).item()
    lo, hi = _interval(np.asarray(stat(resampled), np.float64), ci)
    return point, lo, hi
