import gzip
import json

from conftest import load_script
from predicate_finder import data


def test_load_clearances_parses_sorts_and_skips_incomplete(raw_dir):
    rows = data.load_clearances(use_cache=False)
    assert [r.k_number for r in rows][:2] == ["DEN170073", "K190001"]
    assert all(r.decision_date for r in rows) and len(rows) == 7
    assert rows[0].decision_date == "2018-02-13"
    cached = data.load_clearances()  # second call reads the cache
    assert cached == rows


def test_split_by_date_is_strict(raw_dir):
    train, test = data.split_by_date(data.load_clearances(use_cache=False), "2024-01-01")
    assert all(r.decision_date < "2024-01-01" for r in train)
    assert [r.k_number for r in test] == ["K240006"]


def test_load_product_codes(raw_dir):
    pcs = data.load_product_codes()
    assert pcs["LWS"].implant and pcs["LWS"].device_class == "3"
    assert pcs["DQO"].third_party and pcs["DQO"].regulation_number == "870.1200"


def test_masked_query_removes_gold_words():
    ev = load_script("eval")
    assert ev.masked_query("Blood Glucose Meter Pro", "System, Test, Blood Glucose") == "meter pro"
    assert ev.masked_query("Glucose Test", "Test, Glucose") == ""


def test_build_index_shape_and_cutoff(raw_dir, tmp_path, monkeypatch):
    bi = load_script("build_index")
    monkeypatch.setattr(bi, "RAW", raw_dir)
    monkeypatch.setattr(bi, "ROOT", tmp_path)  # no results/eval.json -> default params
    idx = bi.build("2024-01-01")
    assert idx["source"]["n_records"] == 6 and idx["source"]["cutoff"] == "2024-01-01"
    codes = {c["c"]: c for c in idx["codes"]}
    assert codes["QAS"]["dn"] == ["DEN170073", "2018-02-13", "Delta AI"]
    assert codes["NBW"]["n"] == 2 and codes["LWS"]["n"] == 0 and codes["LWS"]["sub"] == "2"
    rec = idx["records"]
    assert len(rec["k"]) == len(rec["d"]) == len(rec["code"]) == 6
    assert idx["applicants"][rec["app"][0]] == "Delta AI"
    assert rec["d"] == sorted(rec["d"])
    out = tmp_path / "i.json.gz"
    monkeypatch.setattr("sys.argv", ["build_index", "--out", str(out)])
    bi.main()
    assert json.loads(gzip.open(out).read())["source"]["n_records"] == 7
