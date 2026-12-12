import numpy as np

from predicate_finder.data import Clearance, ProductCode
from predicate_finder.model import (ClassMatcher, build_groups, class_weights, keyword_scores,
                                    knn_code_scores, neighbour_overlap, rank, row_max_normalize)


def clr(k, name, code, date="2020-01-01"):
    return Clearance(k, date, "SESE", name, "Acme", code, "Traditional")


def pc(code, name, definition=""):
    return ProductCode(code, name, definition, "2", "800.1", "CV", "Cardio", "1", False, False, False)


CODES = ["AAA", "BBB", "CCC"]
IDS = {c: i for i, c in enumerate(CODES)}


def test_groups_merge_normalized_names_and_split_code_shares():
    rows = [clr("K1", "Blood Glucose Meter", "AAA"), clr("K2", "blood glucose meter!", "BBB"),
            clr("K3", "Blood Glucose Meter", "AAA"), clr("K4", "Catheter", "CCC")]
    g = build_groups(rows, IDS)
    assert g.keys == ["blood glucose meter", "catheter"]
    assert g.records[0] == [0, 1, 2]
    np.testing.assert_allclose(g.code_frac.toarray()[0], [2 / 3, 1 / 3, 0])
    assert g.display[0] == "Blood Glucose Meter"  # most recent spelling


def test_knn_vote_weights_by_relative_score():
    rows = [clr("K1", "a", "AAA"), clr("K2", "b", "BBB")]
    g = build_groups(rows, IDS)
    idx = np.array([[0, 1]])
    val = np.array([[2.0, 1.0]], np.float32)
    s = knn_code_scores(idx, val, g.code_frac, alpha=2.0)
    np.testing.assert_allclose(s[0], [1.0, 0.25, 0.0])


def test_knn_vote_ignores_padding():
    g = build_groups([clr("K1", "a", "AAA")], IDS)
    s = knn_code_scores(np.array([[-1, -1]]), np.zeros((1, 2), np.float32), g.code_frac, 1.0)
    assert (s == 0).all()


def test_rank_uses_prior_for_ties_and_empty_rows():
    scores = np.zeros((1, 3), np.float32)
    prior = np.array([0.1, 1.0, 0.5], np.float32)
    assert rank(scores, k=3, prior=prior).tolist() == [[1, 2, 0]]


def test_row_max_normalize_handles_zero_rows():
    out = row_max_normalize(np.array([[2.0, 1.0], [0.0, 0.0]], np.float32))
    assert out.tolist() == [[1.0, 0.5], [0.0, 0.0]]


def test_class_matcher_and_keyword_baseline_find_named_code():
    pcs = {"AAA": pc("AAA", "Meter, Blood Glucose"), "BBB": pc("BBB", "Catheter, Guide"),
           "CCC": pc("CCC", "Cuff, Blood Pressure", "measures arterial pressure")}
    m = ClassMatcher(sorted(pcs), pcs, 3, IDS)
    s = m.scores(["glucose meter", "arterial pressure cuff"])
    assert s[0].argmax() == 0 and s[1].argmax() == 2
    kw = keyword_scores(["guide catheter"], sorted(pcs), pcs, 3, IDS)
    assert kw[0].argmax() == 1 and kw[0, 1] == 1.0


def test_neighbour_overlap_takes_larger_share():
    keys = ["angiographic catheter", "blood glucose meter"]
    ov = neighbour_overlap(["catheter", "long description of an angiographic catheter for imaging",
                            "zzz", "x"], keys, np.array([0, 0, 1, -1]))
    np.testing.assert_allclose(ov, [1.0, 1.0, 0.0, 0.0])
    ov2 = neighbour_overlap(["glucose strip reader"], keys, np.array([1]))
    np.testing.assert_allclose(ov2, [1 / 3])


def test_class_weights_switch_on_overlap():
    w = class_weights(np.array([0.2, 0.5, 0.9]), strong=0.01, weak=2.0, threshold=0.5)
    np.testing.assert_allclose(w.ravel(), [2.0, 0.01, 0.01])


def test_names_only_matcher_ignores_definitions():
    pcs = {"AAA": pc("AAA", "Meter, Blood Glucose", "arterial pressure words"),
           "BBB": pc("BBB", "Cuff, Blood Pressure")}
    full = ClassMatcher(sorted(pcs), pcs, 3, IDS)
    names = ClassMatcher(sorted(pcs), pcs, 3, IDS, names_only=True)
    assert full.scores(["arterial"])[0, 0] > 0
    assert names.scores(["arterial"])[0].max() == 0
