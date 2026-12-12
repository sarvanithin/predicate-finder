"""Product-code ranking: neighbour votes from similar 510(k)s fused with direct
matching against classification names and definitions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .bm25 import BM25, top_k_sparse
from .data import Clearance, ProductCode
from .text import normalize


@dataclass
class NameGroups:
    """510(k) records grouped by normalized device name (the retrieval unit)."""

    keys: list[str]                 # normalized name, the text that is indexed
    display: list[str]              # most recent original spelling
    records: list[list[int]]        # indices into the clearance list
    code_frac: sparse.csr_matrix    # (n_groups, n_codes) share of each code


def code_text(pc: ProductCode) -> str:
    """Text indexed for direct matching against a classification record."""
    return f"{pc.device_name} {pc.device_name} {pc.definition}"


def build_groups(rows: Sequence[Clearance], code_ids: dict[str, int]) -> NameGroups:
    by_key: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_key.setdefault(normalize(r.device_name), []).append(i)
    keys = list(by_key)
    data, ri, ci = [], [], []
    for g, key in enumerate(keys):
        counts = Counter(rows[i].product_code for i in by_key[key])
        total = sum(counts.values())
        for code, n in counts.items():
            ri.append(g)
            ci.append(code_ids[code])
            data.append(n / total)
    frac = sparse.csr_matrix((np.array(data, np.float32), (ri, ci)),
                             shape=(len(keys), len(code_ids)))
    display = [rows[by_key[k][-1]].device_name for k in keys]
    return NameGroups(keys, display, [by_key[k] for k in keys], frac)


def knn_code_scores(idx: np.ndarray, val: np.ndarray, frac: sparse.csr_matrix,
                    alpha: float) -> np.ndarray:
    """Vote: sum over neighbours of (score / best score)^alpha * code share."""
    n, k = idx.shape
    top = np.where(val[:, :1] > 0, val[:, :1], 1.0)
    w = np.where(idx >= 0, (val / top) ** alpha, 0.0).astype(np.float32)
    rows = np.repeat(np.arange(n), k)
    cols = np.where(idx >= 0, idx, 0).ravel()
    wm = sparse.csr_matrix((w.ravel(), (rows, cols)), shape=(n, frac.shape[0]))
    return np.asarray((wm @ frac).todense(), dtype=np.float32)


def row_max_normalize(m: np.ndarray) -> np.ndarray:
    mx = m.max(axis=1, keepdims=True)
    return np.divide(m, mx, out=np.zeros_like(m), where=mx > 0)


class ClassMatcher:
    """BM25 over classification records: name twice + definition, or the name alone.

    The shipped method uses names only, so description-style queries built from the
    definitions can be evaluated without the definitions being in the index."""

    def __init__(self, codes: Sequence[str], pcs: dict[str, ProductCode], n_codes: int,
                 code_ids: dict[str, int], names_only: bool = False) -> None:
        self.cols = np.array([code_ids[c] for c in codes])
        self.index = BM25([pcs[c].device_name if names_only else code_text(pcs[c])
                           for c in codes])
        self.n_codes = n_codes

    def scores(self, queries: Sequence[str], k: int = 50) -> np.ndarray:
        idx, val = top_k_sparse(self.index.score(queries), k)
        out = np.zeros((len(queries), self.n_codes), np.float32)
        rows = np.repeat(np.arange(len(queries)), k)
        ok = idx.ravel() >= 0
        out[rows[ok], self.cols[idx.ravel()[ok]]] = val.ravel()[ok]
        return out


def keyword_scores(queries: Sequence[str], codes: Sequence[str], pcs: dict[str, ProductCode],
                   n_codes: int, code_ids: dict[str, int]) -> np.ndarray:
    """Plain baseline: Jaccard overlap of token sets with classification device names."""
    from .text import tokenize

    names = [set(tokenize(pcs[c].device_name)) for c in codes]
    inv: dict[str, list[int]] = {}
    for j, toks in enumerate(names):
        for t in toks:
            inv.setdefault(t, []).append(j)
    out = np.zeros((len(queries), n_codes), np.float32)
    for i, q in enumerate(queries):
        qt = set(tokenize(q))
        hits = Counter(j for t in qt for j in inv.get(t, ()))
        for j, inter in hits.items():
            out[i, code_ids[codes[j]]] = inter / len(qt | names[j])
    return out


def neighbour_overlap(queries: Sequence[str], keys: Sequence[str], top1: np.ndarray) -> np.ndarray:
    """Word overlap between each query and its closest indexed name (BM25 top-1): the
    larger of the shares of query words and of name words the two have in common."""
    from .text import tokenize

    out = np.zeros(len(queries), np.float32)
    for i, (q, j) in enumerate(zip(queries, top1)):
        qs = set(tokenize(q))
        if not qs or j < 0:
            continue
        ns = set(tokenize(keys[j]))
        shared = len(qs & ns)
        out[i] = max(shared / len(qs), shared / len(ns) if ns else 0.0)
    return out


def class_weights(overlap: np.ndarray, strong: float, weak: float, threshold: float) -> np.ndarray:
    """Per-query weight of the classification match: `strong` when the closest cleared
    device name overlaps the query by at least `threshold`, else `weak`."""
    return np.where(overlap >= threshold, strong, weak).astype(np.float32)[:, None]


def rank(scores: np.ndarray, k: int = 10, prior: np.ndarray | None = None) -> np.ndarray:
    """Top-k code ids per row; ties (including all-zero rows) broken by prior."""
    if prior is not None:
        scores = scores + 1e-6 * prior[None, :]
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)
