"""Ranking metrics with bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np


def ranks_of_gold(ranked: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """1-based rank of the gold id in each row of `ranked`; 0 if absent."""
    hit = ranked == gold[:, None]
    pos = hit.argmax(axis=1) + 1
    return np.where(hit.any(axis=1), pos, 0)


def per_query(ranked: np.ndarray, gold: np.ndarray) -> dict[str, np.ndarray]:
    r = ranks_of_gold(ranked, gold)
    return {
        "top1": (r == 1).astype(float),
        "top3": ((r >= 1) & (r <= 3)).astype(float),
        "top5": ((r >= 1) & (r <= 5)).astype(float),
        "mrr": np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0),
    }


def bootstrap_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def summarize(values: dict[str, np.ndarray], ci: bool = True) -> dict[str, object]:
    out: dict[str, object] = {}
    for name, x in values.items():
        out[name] = round(float(x.mean()), 4) if len(x) else None
        if ci:
            out[f"{name}_ci95"] = bootstrap_ci(x)
    return out
