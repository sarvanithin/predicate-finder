import numpy as np

from predicate_finder.metrics import bootstrap_ci, per_query, ranks_of_gold, summarize


def test_ranks_and_per_query_metrics():
    ranked = np.array([[1, 2, 3, 4, 5, 6], [2, 1, 3, 4, 5, 6], [9, 8, 7, 6, 5, 4], [9, 8, 7, 6, 5, 1]])
    gold = np.array([1, 1, 1, 1])
    assert ranks_of_gold(ranked, gold).tolist() == [1, 2, 0, 6]
    m = per_query(ranked, gold)
    assert m["top1"].tolist() == [1, 0, 0, 0]
    assert m["top3"].tolist() == [1, 1, 0, 0]
    assert m["top5"].tolist() == [1, 1, 0, 0]
    np.testing.assert_allclose(m["mrr"], [1, 0.5, 0, 1 / 6])


def test_bootstrap_ci_brackets_mean():
    x = np.r_[np.ones(300), np.zeros(700)]
    lo, hi = bootstrap_ci(x)
    assert lo < 0.3 < hi and hi - lo < 0.07


def test_summarize_rounds_and_adds_ci():
    out = summarize({"top1": np.array([1.0, 0.0])})
    assert out["top1"] == 0.5 and len(out["top1_ci95"]) == 2
