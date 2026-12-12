import math

import numpy as np

from predicate_finder.bm25 import BM25, top_k_dense, top_k_sparse
from predicate_finder.text import tokenize

DOCS = ["blood glucose meter", "glucose test strip", "angiographic catheter",
        "catheter catheter guide", "blood pressure cuff"]


def brute_force(query, docs, k1=1.2, b=0.75):
    toks = [tokenize(d) for d in docs]
    n, avgdl = len(docs), sum(map(len, toks)) / len(docs)
    scores = []
    for t in toks:
        s = 0.0
        for q in set(tokenize(query)):
            df = sum(q in d for d in toks)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            tf = t.count(q)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avgdl))
        scores.append(s)
    return np.array(scores)


def test_scores_match_reference_formula():
    index = BM25(DOCS)
    for q in ["blood glucose", "catheter", "glucose strips", "unknown words"]:
        got = np.asarray(index.score([q]).todense()).ravel()
        np.testing.assert_allclose(got, brute_force(q, DOCS), rtol=1e-5, atol=1e-6)


def test_repeated_query_terms_count_once():
    index = BM25(DOCS)
    a = index.score(["catheter"]).toarray()
    b = index.score(["catheter catheter catheters"]).toarray()
    np.testing.assert_allclose(a, b)


def test_top_k_sparse_orders_and_pads():
    index = BM25(DOCS)
    idx, val = top_k_sparse(index.score(["catheter", "zzz"]), 3)
    assert list(idx[0][:2]) == [3, 2]  # higher tf wins
    assert idx[0][2] == -1 and val[0][2] == 0
    assert (idx[1] == -1).all()


def test_top_k_sparse_breaks_ties_on_lower_index():
    index = BM25(["alpha beta", "alpha beta", "alpha"])
    idx, _ = top_k_sparse(index.score(["beta"]), 2)
    assert list(idx[0]) == [0, 1]


def test_top_k_dense():
    idx, val = top_k_dense(np.array([[0.1, 0.9, 0.5], [3.0, 1.0, 2.0]]), 2)
    assert idx.tolist() == [[1, 2], [0, 2]]
    assert val[1].tolist() == [3.0, 2.0]
