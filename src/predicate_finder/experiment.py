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
from .model import (ClassMatcher, build_groups, class_weights, keyword_scores, knn_code_scores,
                    neighbour_overlap, rank, row_max_normalize)
from .retrievers import BM25Retriever, CharTfidfRetriever, DenseRetriever

K_MAX = 200
KNN_GRID = {"k": (25, 50, 100, 200), "alpha": (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)}
CLASS_GRID = {"strong": (0.0, 0.005, 0.01, 0.02, 0.05, 0.1),
              "weak": (0.0, 0.25, 0.5, 1.0, 2.0, 4.0), "threshold": (0.34, 0.5, 0.67)}
EXTRA_GRID = (0.0, 0.25, 0.5, 1.0)
FUSIONS = {
    "hybrid_bm25": ("bm25",),
    "hybrid_bm25_char": ("bm25", "char"),
    "hybrid_bm25_dense": ("bm25", "dense"),
    "hybrid_all": ("bm25", "char", "dense"),
}


@dataclass
class Params:
    knn: dict[str, dict[str, float]] = field(default_factory=dict)  # retriever -> {k, alpha}
    cls: dict[str, float] = field(default_factory=dict)  # strong, weak, threshold
    fusion: dict[str, dict[str, float]] = field(default_factory=dict)  # method -> extra weights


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
        self.class_codes = sorted(pcs)
        self.matcher = ClassMatcher(self.class_codes, pcs, len(codes), self.code_ids)
        self.name_matcher = ClassMatcher(self.class_codes, pcs, len(codes), self.code_ids,
                                         names_only=True)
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
            "bm25_class_names": rank(self.name_matcher.scores(queries), prior=self.prior),
        }


class Components:
    """Normalized per-query score matrices that the fusions combine."""

    def __init__(self, split: Split, queries: Sequence[str], params: Params | None = None):
        self.split = split
        self.nbs = split.neighbours(queries)
        self.cls = row_max_normalize(split.name_matcher.scores(queries))
        self.overlap = neighbour_overlap(queries, split.groups.keys, self.nbs["bm25"][0][:, 0])
        self.knn: dict[str, np.ndarray] = {}
        if params is not None:
            for name, nb in self.nbs.items():
                p = params.knn[name]
                self.knn[name] = split.knn(nb, int(p["k"]), p["alpha"])

    def fuse(self, parts: Sequence[str], cls: dict[str, float], extra: dict[str, float]):
        s = row_max_normalize(self.knn["bm25"])
        s = s + class_weights(self.overlap, cls["strong"], cls["weak"], cls["threshold"]) * self.cls
        for name in parts[1:]:
            if extra.get(name):
                s = s + extra[name] * row_max_normalize(self.knn[name])
        return rank(s, prior=self.split.prior)


def _mrr(ranked: np.ndarray, gold: np.ndarray) -> float:
    return float(per_query(ranked, gold)["mrr"].mean())


def tune(split: Split, sets: Sequence[tuple[Sequence[str], np.ndarray]]) -> Params:
    """Pick k/alpha per retriever, then fusion weights, maximizing mean MRR over the dev
    query sets (device names decided in the dev year)."""
    params = Params()
    comps = [Components(split, q) for q, _ in sets]
    golds = [g for _, g in sets]
    for name in comps[0].nbs:
        def objective(ka, name=name):
            return np.mean([_mrr(rank(split.knn(c.nbs[name], *ka), prior=split.prior), g)
                            for c, g in zip(comps, golds)])
        best = max(product(KNN_GRID["k"], KNN_GRID["alpha"]), key=objective)
        params.knn[name] = {"k": best[0], "alpha": best[1]}
        for c in comps:
            c.knn[name] = split.knn(c.nbs[name], *best)
    best_cls = max(
        (dict(strong=a, weak=b, threshold=t) for a, b, t in
         product(CLASS_GRID["strong"], CLASS_GRID["weak"], CLASS_GRID["threshold"])),
        key=lambda w: np.mean([_mrr(c.fuse(("bm25",), w, {}), g) for c, g in zip(comps, golds)]))
    params.cls = best_cls
    for method, parts in FUSIONS.items():
        if not all(p in comps[0].knn for p in parts):
            continue
        grids = [EXTRA_GRID if p in parts else (0.0,) for p in ("char", "dense")]
        best_w = max((dict(char=x, dense=d) for x, d in product(*grids)),
                     key=lambda w: np.mean([_mrr(c.fuse(parts, best_cls, w), g)
                                            for c, g in zip(comps, golds)]))
        params.fusion[method] = best_w
    return params


def run_methods(split: Split, queries: Sequence[str], params: Params,
                skip: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """Ranked code ids (n, 10) for every method."""
    out = {k: v for k, v in split.baselines(queries).items() if k not in skip}
    comp = Components(split, queries, params)
    for name, raw in comp.knn.items():
        out[f"{name}_knn"] = rank(raw, prior=split.prior)
    for method, w in params.fusion.items():
        out[method] = comp.fuse(FUSIONS[method], params.cls, w)
    return out
