"""Okapi BM25 over short texts, implemented with sparse matrices.

Scoring mirrors web/lib/bm25.ts: Lucene-style idf ln(1 + (N - df + 0.5) / (df + 0.5)),
each distinct query term counted once.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import sparse

from .text import tokenize


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.2, b: float = 0.75,
                 tokenizer: Callable[[str], list[str]] = tokenize) -> None:
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        for i, doc in enumerate(docs):
            for tok in tokenizer(doc):
                rows.append(i)
                cols.append(self.vocab.setdefault(tok, len(self.vocab)))
        n_docs, n_terms = len(docs), len(self.vocab)
        tf = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                               shape=(n_docs, n_terms))
        tf.sum_duplicates()
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = float(dl.mean()) if n_docs else 1.0
        df = np.bincount(tf.indices, minlength=n_terms)
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        norm = k1 * (1.0 - b + b * dl[tf.row] / avgdl)
        w = self.idf[tf.col] * tf.data * (k1 + 1.0) / (tf.data + norm)
        # term-major matrix so a query is a sparse row selection
        self.weights = sparse.csr_matrix((w.astype(np.float32), (tf.col, tf.row)),
                                         shape=(n_terms, n_docs))
        self.n_docs = n_docs

    def query_matrix(self, queries: Sequence[str]) -> sparse.csr_matrix:
        rows, cols = [], []
        for i, q in enumerate(queries):
            for t in set(self.tokenizer(q)):
                j = self.vocab.get(t)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        return sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                                 shape=(len(queries), len(self.vocab)))

    def score(self, queries: Sequence[str]) -> sparse.csr_matrix:
        """(n_queries, n_docs) sparse score matrix."""
        return (self.query_matrix(queries) @ self.weights).tocsr()


def top_k_sparse(scores: sparse.csr_matrix, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k of a sparse matrix. Missing slots are index -1, score 0.

    Ties break on lower document index, matching the TypeScript engine.
    """
    n = scores.shape[0]
    idx = np.full((n, k), -1, dtype=np.int64)
    val = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        s, e = scores.indptr[i], scores.indptr[i + 1]
        if s == e:
            continue
        cols, data = scores.indices[s:e], scores.data[s:e]
        order = np.lexsort((cols, -data))[:k]
        idx[i, : len(order)] = cols[order]
        val[i, : len(order)] = data[order]
    return idx, val


def top_k_dense(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    pv = np.take_along_axis(scores, part, axis=1)
    order = np.argsort(-pv, axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1), np.take_along_axis(pv, order, axis=1)
