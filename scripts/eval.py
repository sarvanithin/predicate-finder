"""Time-split evaluation of product-code prediction.

Dev (for tuning): index 510(k)s decided before 2023-01-01, query 2023 decisions.
Test: index 510(k)s decided before 2024-01-01, query every 510(k) decided on or
after 2024-01-01. Query text = the 510(k) device_name. Writes results/eval.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predicate_finder.data import CACHE, PANEL_NAMES, load_clearances, load_product_codes, split_by_date  # noqa: E402
from predicate_finder.experiment import Params, Split, run_methods, tune  # noqa: E402
from predicate_finder.metrics import per_query, summarize  # noqa: E402
from predicate_finder.model import neighbour_overlap  # noqa: E402
from predicate_finder.text import normalize, tokenize  # noqa: E402

DEV_CUTOFF, TEST_CUTOFF = "2023-01-01", "2024-01-01"
DEPLOYABLE = {"majority", "keyword_class", "bm25_class", "bm25_class_names", "bm25_knn",
              "hybrid_bm25"}


def masked_query(query: str, gold_name: str) -> str:
    """Drop every query token that also appears in the gold code's classification name."""
    banned = set(tokenize(gold_name))
    return " ".join(t for t in tokenize(query) if t not in banned)


def score_methods(ranked: dict[str, np.ndarray], gold: np.ndarray, codes: list[str],
                  pcs, mask: np.ndarray | None = None) -> dict[str, dict]:
    sel = np.ones(len(gold), bool) if mask is None else mask
    gold_codes = [codes[g] for g in gold]
    has_meta = np.array([c in pcs for c in gold_codes])
    out = {}
    for name, r in ranked.items():
        r, g = r[sel], gold[sel]
        row = summarize(per_query(r, g))
        top1 = [codes[i] for i in r[:, 0]]
        gm = has_meta[sel]
        gold_sel = [c for c, s in zip(gold_codes, sel) if s]
        panel_ok = np.array([t in pcs and pcs[t].review_panel == pcs[gc].review_panel
                             for t, gc, ok in zip(top1, gold_sel, gm) if ok], float)
        class_ok = np.array([t in pcs and pcs[t].device_class == pcs[gc].device_class
                             for t, gc, ok in zip(top1, gold_sel, gm) if ok], float)
        row.update({f"panel_{k}": v for k, v in summarize({"top1": panel_ok}).items()})
        row.update({f"class_{k}": v for k, v in summarize({"acc": class_ok}).items()})
        row["n"] = int(sel.sum())
        out[name] = row
    return out


def weak_match_table(ranked: np.ndarray, gold: np.ndarray, cov: np.ndarray) -> list[dict]:
    """Accuracy of the shipped method split by the API's weak-match rule (overlap < 0.5)."""
    pq = per_query(ranked, gold)
    out = []
    for label, m in (("strong (overlap >= 0.5)", cov >= 0.5), ("weak (overlap < 0.5)", cov < 0.5)):
        out.append({"bucket": label, "share": round(float(m.mean()), 4),
                    **summarize({"top1": pq["top1"][m], "top5": pq["top5"][m]})})
    return out


def shown_recall(ranked: dict[str, np.ndarray], gold: np.ndarray, shipped: str) -> dict:
    shown = np.concatenate([ranked[shipped][:, :5], ranked["bm25_class_names"][:, :3]], axis=1)
    return summarize({"recall": (shown == gold[:, None]).any(axis=1).astype(float)})


def per_panel(ranked: np.ndarray, gold: np.ndarray, codes: list[str], pcs) -> list[dict]:
    pq = per_query(ranked, gold)
    panels = np.array([pcs[codes[g]].review_panel if codes[g] in pcs else "?" for g in gold])
    rows = []
    for p, n in Counter(panels).most_common():
        m = panels == p
        rows.append({"panel": p, "n": int(n),
                     "specialty": PANEL_NAMES.get(p, p),
                     "top1": round(float(pq["top1"][m].mean()), 4),
                     "top5": round(float(pq["top5"][m].mean()), 4)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrievers", default="bm25,char,dense")
    ap.add_argument("--dev-sample", type=int, default=3000)
    ap.add_argument("--test-sample", type=int, default=0, help="0 = all test records")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "eval.json"))
    args = ap.parse_args()
    retrievers = tuple(args.retrievers.split(","))
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    rows, pcs = load_clearances(), load_product_codes()
    codes = sorted(set(pcs) | {r.product_code for r in rows})
    code_ids = {c: i for i, c in enumerate(codes)}

    # ---- dev split: tune hyper-parameters, never touching 2024+ data
    dev_train, rest = split_by_date(rows, DEV_CUTOFF)
    dev_q = [r for r in rest if r.decision_date < TEST_CUTOFF]
    dev_q = [dev_q[i] for i in sorted(rng.choice(len(dev_q), min(args.dev_sample, len(dev_q)),
                                                 replace=False))]
    dev = Split(dev_train, pcs, codes, CACHE, retrievers)
    params = tune(dev, [([r.device_name for r in dev_q],
                         np.array([code_ids[r.product_code] for r in dev_q]))])
    print("tuned", asdict(params), f"{time.time() - t0:.0f}s", file=sys.stderr)
    del dev

    # ---- test split
    train, test = split_by_date(rows, TEST_CUTOFF)
    if args.test_sample:
        test = [test[i] for i in sorted(rng.choice(len(test), args.test_sample, replace=False))]
    split = Split(train, pcs, codes, CACHE, retrievers)
    queries = [r.device_name for r in test]
    gold = np.array([code_ids[r.product_code] for r in test])
    t1 = time.time()
    ranked = run_methods(split, queries, params)
    method_secs = time.time() - t1

    train_names = set(split.groups.keys)
    class_names = {normalize(pc.device_name) for pc in pcs.values()}
    train_codes = {r.product_code for r in train}
    seen_name = np.array([normalize(q) in train_names for q in queries])
    eq_class = np.array([normalize(q) in class_names for q in queries])
    novel = ~seen_name & ~eq_class
    unseen_code = np.array([r.product_code not in train_codes for r in test])
    prior_pairs = {(normalize(r.applicant), r.product_code) for r in train}
    repeat_applicant = np.array([(normalize(r.applicant), r.product_code) in prior_pairs for r in test])

    # ---- harder variant: strip words shared with the gold classification name
    masked = [masked_query(r.device_name, pcs[r.product_code].device_name
                           if r.product_code in pcs else "") for r in test]
    keep = np.array([bool(m) for m in masked])
    m_idx = np.flatnonzero(keep)
    ranked_masked = run_methods(split, [masked[i] for i in m_idx], params)

    # ---- description-style stress test: classification definitions as queries. Not used
    # for tuning. bm25_class indexes the definitions themselves, so it is skipped; the
    # shipped classification matcher indexes names only.
    def_codes = sorted(c for c, pc in pcs.items() if pc.definition and c in train_codes)
    ranked_def = run_methods(split, [pcs[c].definition for c in def_codes], params,
                             skip=("bm25_class",))
    gold_def = np.array([code_ids[c] for c in def_codes])

    shipped = "bm25_knn"
    top1 = split.retrievers["bm25"].search(queries, 1)[0][:, 0]
    cov = neighbour_overlap(queries, split.groups.keys, top1)
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "index": f"510(k) records decided before {TEST_CUTOFF}",
            "queries": f"510(k) records decided on or after {TEST_CUTOFF} (device_name only)",
            "tuning": f"index before {DEV_CUTOFF}, {len(dev_q)} device names decided in 2023",
            "n_index_records": len(train), "n_index_names": len(split.groups.keys),
            "n_test": len(test), "n_product_codes": len(codes), "seed": args.seed,
        },
        "leakage": {
            "exact_name_in_index_share": round(float(seen_name.mean()), 4),
            "equals_classification_name_share": round(float(eq_class.mean()), 4),
            "novel_name_share": round(float(novel.mean()), 4),
            "gold_code_absent_from_index_share": round(float(unseen_code.mean()), 4),
            "masked_empty_dropped": int((~keep).sum()),
            "applicant_already_cleared_gold_code_share": round(float(repeat_applicant.mean()), 4),
        },
        "params": asdict(params),
        "shipped_method": shipped,
        "deployable_methods": sorted(DEPLOYABLE),
        "results": {
            "all": score_methods(ranked, gold, codes, pcs),
            "novel_names": score_methods(ranked, gold, codes, pcs, novel),
            "seen_names": score_methods(ranked, gold, codes, pcs, seen_name),
            "new_applicant_for_code": score_methods(ranked, gold, codes, pcs, ~repeat_applicant),
            "masked": score_methods(ranked_masked, gold[m_idx], codes, pcs),
            "definitions": score_methods(ranked_def, gold_def, codes, pcs),
        },
        "weak_match": weak_match_table(ranked[shipped], gold, cov),
        "shown_codes_recall": {
            "description": "Share of queries whose correct code is among the codes the demo shows: "
                           "top 5 of the ranking plus the top 3 classification-name matches.",
            "all": shown_recall(ranked, gold, shipped),
            "definitions": shown_recall(ranked_def, gold_def, shipped),
        },
        "per_panel": per_panel(ranked[shipped], gold, codes, pcs),
        "offline_seconds_all_methods": round(method_secs, 1),
    }
    # queries + Python rankings for the TypeScript parity check (web/scripts/parity.ts)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "parity_queries.json").write_text(json.dumps({
        "cutoff": TEST_CUTOFF, "method": shipped,
        "queries": queries, "gold": [codes[g] for g in gold],
        "python_top10": [[codes[c] for c in row] for row in ranked[shipped]],
    }))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    for variant, res in result["results"].items():
        print(f"\n[{variant}] n={next(iter(res.values()))['n']}")
        for name, r in res.items():
            print(f"  {name:20s} top1={r['top1']:.3f} top3={r['top3']:.3f} top5={r['top5']:.3f} "
                  f"mrr={r['mrr']:.3f} panel={r['panel_top1']:.3f} class={r['class_acc']:.3f}")
    print(json.dumps(result["weak_match"]))
    print(json.dumps(result["shown_codes_recall"]))
    print(json.dumps(result["leakage"]), f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
