"""Offline experiment harness: builds every method over one time split and
returns ranked product-code ids so scripts/eval.py can score them."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

from .data import Clearance, ProductCode
from .metrics import per_query
from .model import (ClassMatcher, build_groups, keyword_scores, knn_code_scores, rank,
                    row_max_normalize)
from .retrievers import BM25Retriever, CharTfidfRetriever, DenseRetriever

K_MAX = 200
KNN_GRID = {"k": (25, 50, 100, 200), "alpha": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)}
FUSION_GRID = {"class": (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5),
               "char": (0.0, 0.25, 0.5, 1.0), "dense": (0.0, 0.25, 0.5, 1.0)}


@dataclass
class Params:
    knn: dict[str, dict[str, float]] = field(default_factory=dict)  # retriever -> {k, alpha}
    fusion: dict[str, dict[str, float]] = field(default_factory=dict)  # method -> weights


class Split:
    """All components for one (index rows, query rows) pair."""

    def __init__(self, train: Sequence[Clearance], pcs: dict[str, ProductCode],
                 codes: list[str], cache_dir: Path, retrievers: Sequence[str]) -> None:
        self.codes = codes
        self.code_ids = {c: i for i, c in enumerate(codes)}
        self.pcs = pcs
        self.groups = build_groups(train, self.code_ids)
        counts = Counter(r.product_code for r in train)
        prior = np.array([counts.get(c, 0) for c in codes], np.float32)
        self.prior = prior / prior.max()
        class_codes = sorted(pcs)
        self.matcher = ClassMatcher(class_codes, pcs, len(codes), self.code_ids)
        self.class_codes = class_codes
        self.retrievers = {}
        docs = self.groups.keys
        if "bm25" in retrievers:
            self.retrievers["bm25"] = BM25Retriever(docs)
        if "char" in retrievers:
            self.retrievers["char"] = CharTfidfRetriever(docs)
        if "dense" in retrievers:
            self.retrievers["dense"] = DenseRetriever(docs, cache_dir)

    def neighbours(self, queries: Sequence[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {name: r.search(queries, K_MAX) for name, r in self.retrievers.items()}

    def knn(self, nb: tuple[np.ndarray, np.ndarray], k: int, alpha: float) -> np.ndarray:
        idx, val = nb
        return knn_code_scores(idx[:, :k], val[:, :k], self.groups.code_frac, alpha)

    def baselines(self, queries: Sequence[str]) -> dict[str, np.ndarray]:
        n = len(queries)
        return {
            "majority": rank(np.zeros((n, len(self.codes)), np.float32), prior=self.prior),
            "keyword_class": rank(keyword_scores(queries, self.class_codes, self.pcs,
                                                 len(self.codes), self.code_ids),
                                  prior=self.prior),
            "bm25_class": rank(self.matcher.scores(queries), prior=self.prior),
        }


def _mrr(ranked: np.ndarray, gold: np.ndarray) -> float:
    return float(per_query(ranked, gold)["mrr"].mean())


FUSIONS = {
    "hybrid_bm25": ("bm25",),
    "hybrid_bm25_char": ("bm25", "char"),
    "hybrid_bm25_dense": ("bm25", "dense"),
    "hybrid_all": ("bm25", "char", "dense"),
}


def tune(split: Split, queries: Sequence[str], gold: np.ndarray) -> Params:
    """Pick k/alpha per retriever, then fusion weights, by MRR on a dev split."""
    params = Params()
    nbs = split.neighbours(queries)
    knn_scores = {}
    for name, nb in nbs.items():
        best = max(product(KNN_GRID["k"], KNN_GRID["alpha"]),
                   key=lambda ka: _mrr(rank(split.knn(nb, *ka), prior=split.prior), gold))
        params.knn[name] = {"k": best[0], "alpha": best[1]}
        knn_scores[name] = row_max_normalize(split.knn(nb, *best))
    cls = row_max_normalize(split.matcher.scores(queries))
    for method, parts in FUSIONS.items():
        if not all(p in knn_scores for p in parts):
            continue
        grid = product(FUSION_GRID["class"],
                       FUSION_GRID["char"] if "char" in parts else (0.0,),
                       FUSION_GRID["dense"] if "dense" in parts else (0.0,))
        best_w, best_m = None, -1.0
        for wc, wx, wd in grid:
            s = knn_scores["bm25"] + wc * cls
            if wx:
                s = s + wx * knn_scores["char"]
            if wd:
                s = s + wd * knn_scores["dense"]
            m = _mrr(rank(s, prior=split.prior), gold)
            if m > best_m:
                best_w, best_m = {"class": wc, "char": wx, "dense": wd}, m
        params.fusion[method] = best_w
    return params


def run_methods(split: Split, queries: Sequence[str], params: Params) -> dict[str, np.ndarray]:
    """Ranked code ids (n, 10) for every method."""
    out = split.baselines(queries)
    nbs = split.neighbours(queries)
    knn_scores = {}
    for name, nb in nbs.items():
        p = params.knn[name]
        raw = split.knn(nb, int(p["k"]), p["alpha"])
        out[f"{name}_knn"] = rank(raw, prior=split.prior)
        knn_scores[name] = row_max_normalize(raw)
    cls = row_max_normalize(split.matcher.scores(queries))
    for method, w in params.fusion.items():
        s = knn_scores["bm25"] + w["class"] * cls
        if w["char"]:
            s = s + w["char"] * knn_scores["char"]
        if w["dense"]:
            s = s + w["dense"] * knn_scores["dense"]
        out[method] = rank(s, prior=split.prior)
    return out
