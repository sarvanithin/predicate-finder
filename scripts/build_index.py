"""Export the compact search index used by the web API (web/data/index.json.gz).

The TypeScript engine rebuilds name groups and BM25 postings from these records at
cold start, using the same tokenizer, so only raw fields are shipped.

  python scripts/build_index.py                       # all records -> web/data
  python scripts/build_index.py --cutoff 2024-01-01 --out data/cache/index-pre2024.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predicate_finder.data import PANEL_NAMES, RAW, load_clearances, load_product_codes  # noqa: E402

DEFAULT_PARAMS = {"k1": 1.2, "b": 0.75, "knn_k": 50, "alpha": 8.0, "class_strong": 0.0,
                  "class_weak": 0.0, "class_threshold": 0.5, "class_k": 50, "prior_eps": 1e-6}


def shipped_params() -> dict:
    """Hyper-parameters tuned on the dev split, read from results/eval.json."""
    params = dict(DEFAULT_PARAMS)
    path = ROOT / "results" / "eval.json"
    if path.exists():
        ev = json.loads(path.read_text())
        knn = ev["params"]["knn"]["bm25"]
        cls = ev["params"]["cls"] if ev["shipped_method"] == "hybrid_bm25" else {}
        params.update(knn_k=int(knn["k"]), alpha=float(knn["alpha"]),
                      class_strong=float(cls.get("strong", 0.0)),
                      class_weak=float(cls.get("weak", 0.0)),
                      class_threshold=float(cls.get("threshold", 0.5)))
    return params


def build(cutoff: str | None) -> dict:
    rows, pcs = load_clearances(), load_product_codes()
    if cutoff:
        rows = [r for r in rows if r.decision_date < cutoff]
    codes = sorted(set(pcs) | {r.product_code for r in rows})
    code_ix = {c: i for i, c in enumerate(codes)}
    counts = Counter(r.product_code for r in rows)
    de_novo: dict[str, list] = {}
    for r in rows:  # rows are date-sorted; keep the earliest De Novo grant per code
        if r.decision_code == "DENG" and r.product_code not in de_novo:
            de_novo[r.product_code] = [r.k_number, r.decision_date, r.applicant]
    code_rows = []
    for c in codes:
        pc = pcs.get(c)
        code_rows.append({
            "c": c, "n": counts.get(c, 0), "dn": de_novo.get(c),
            **({} if pc is None else {
                "name": pc.device_name, "def": pc.definition, "cls": pc.device_class,
                "reg": pc.regulation_number, "panel": pc.review_panel,
                "spec": PANEL_NAMES.get(pc.review_panel, ""), "sub": pc.submission_type_id,
                "imp": int(pc.implant), "ls": int(pc.life_sustaining), "tp": int(pc.third_party),
            }),
        })
    applicants: dict[str, int] = {}
    rec = {"k": [], "d": [], "name": [], "app": [], "code": [], "dc": []}
    for r in rows:
        rec["k"].append(r.k_number)
        rec["d"].append(int(r.decision_date.replace("-", "")))
        rec["name"].append(r.device_name)
        rec["app"].append(applicants.setdefault(r.applicant, len(applicants)))
        rec["code"].append(code_ix[r.product_code])
        rec["dc"].append(r.decision_code)
    manifest = json.loads((RAW / "manifest.json").read_text())
    return {
        "version": 1,
        "source": {
            "export_date": manifest["endpoints"]["510k"]["export_date"],
            "download_date": manifest["download_date"],
            "cutoff": cutoff, "n_records": len(rows), "n_codes": len(codes),
            "max_decision_date": rows[-1].decision_date if rows else None,
        },
        "params": shipped_params(),
        "codes": code_rows,
        "applicants": list(applicants),
        "records": rec,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default=None, help="only records decided before YYYY-MM-DD")
    ap.add_argument("--out", default=str(ROOT / "web" / "data" / "index.json.gz"))
    args = ap.parse_args()
    index = build(args.cutoff)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(index, separators=(",", ":")).encode()
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as fh:
        fh.write(payload)  # mtime=0 keeps the file byte-identical across rebuilds
    print(f"{out}: {index['source']['n_records']} records, {len(index['codes'])} codes, "
          f"{len(payload) / 1e6:.1f} MB raw, {out.stat().st_size / 1e6:.1f} MB gzip")


if __name__ == "__main__":
    main()
