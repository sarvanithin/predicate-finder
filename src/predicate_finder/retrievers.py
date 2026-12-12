"""Retrievers over a list of document strings. Each returns row-wise top-k (idx, score)."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .bm25 import BM25, top_k_dense, top_k_sparse
from .text import normalize


class Retriever(Protocol):
    name: str

    def search(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, docs: Sequence[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.index = BM25(docs, k1=k1, b=b)

    def search(self, queries: Sequence[str], k: int, batch: int = 1024):
        out_i, out_v = [], []
        for s in range(0, len(queries), batch):
            i, v = top_k_sparse(self.index.score(queries[s : s + batch]), k)
            out_i.append(i)
            out_v.append(v)
        return np.vstack(out_i), np.vstack(out_v)


class CharTfidfRetriever:
    name = "tfidf_char"

    def __init__(self, docs: Sequence[str], ngram: tuple[int, int] = (3, 5)) -> None:
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=2,
                                   sublinear_tf=True, dtype=np.float32,
                                   preprocessor=normalize)
        self.mat = self.vec.fit_transform(docs).T.tocsr()

    def search(self, queries: Sequence[str], k: int, batch: int = 512):
        out_i, out_v = [], []
        for s in range(0, len(queries), batch):
            q = self.vec.transform(queries[s : s + batch])
            i, v = top_k_sparse((q @ self.mat).tocsr(), k)
            out_i.append(i)
            out_v.append(v)
        return np.vstack(out_i), np.vstack(out_v)


class DenseRetriever:
    """sentence-transformers MiniLM; embeddings cached on disk by content hash."""

    name = "dense_minilm"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, docs: Sequence[str], cache_dir: Path) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.model_name)
        self.emb = self._encode_cached(list(docs), cache_dir)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=256, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def _encode_cached(self, texts: list[str], cache_dir: Path) -> np.ndarray:
        h = hashlib.sha1("\n".join(texts).encode()).hexdigest()[:16]
        path = cache_dir / f"minilm-{h}.npy"
        if path.exists():
            return np.load(path)
        emb = self._encode(texts).astype(np.float32)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def search(self, queries: Sequence[str], k: int, batch: int = 512):
        q = self._encode(list(queries))
        out_i, out_v = [], []
        for s in range(0, len(q), batch):
            i, v = top_k_dense(q[s : s + batch] @ self.emb.T, k)
            out_i.append(i)
            out_v.append(v)
        return np.vstack(out_i), np.vstack(out_v)
