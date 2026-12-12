"""Render the README headline tables from results/*.json between marker comments."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "majority": "Most frequent code (baseline)",
    "keyword_class": "Keyword match on classification names (baseline)",
    "bm25_class": "BM25 on classification names + definitions",
    "bm25_class_names": "BM25 on classification names only",
    "bm25_knn": "**Shipped: BM25 neighbour vote over 510(k) names**",
    "char_knn": "Char n-gram TF-IDF neighbour vote",
    "dense_knn": "MiniLM embedding neighbour vote",
    "hybrid_bm25": "BM25 vote + gated classification-name match (tuned weight 0)",
    "hybrid_bm25_char": "BM25 + char n-grams",
    "hybrid_bm25_dense": "BM25 + MiniLM",
    "hybrid_all": "BM25 + char n-grams + MiniLM",
}


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def ci(c: list[float]) -> str:
    return f"{c[0] * 100:.1f} to {c[1] * 100:.1f}"


def render() -> str:
    ev = json.loads((ROOT / "results" / "eval.json").read_text())
    all_ = ev["results"]["all"]
    lines = [
        f"Test set: {ev['protocol']['n_test']:,} 510(k)s decided on or after 2024-01-01, queried by device "
        f"name; index: {ev['protocol']['n_index_records']:,} 510(k)s decided before 2024-01-01. "
        "95% bootstrap intervals in brackets.",
        "",
        "| Method | Top-1 code | Top-3 | Top-5 | MRR | Panel top-1 | Class acc. |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in sorted(all_.items(), key=lambda kv: kv[1]["top1"]):
        lines.append(f"| {LABELS.get(name, name)} | {pct(r['top1'])} [{ci(r['top1_ci95'])}] | "
                     f"{pct(r['top3'])} | {pct(r['top5'])} | {r['mrr']:.3f} | {pct(r['panel_top1'])} | "
                     f"{pct(r['class_acc'])} |")
    s = ev["shipped_method"]
    lines += ["", "| Query set | n | Shipped top-1 | Shipped top-5 | Class-name match top-1 | "
              "Best offline top-1 | Shown codes contain answer |", "|---|---|---|---|---|---|---|"]
    names = {"all": "All test 510(k)s", "novel_names": "Device name never seen in index",
             "seen_names": "Exact device name already in index",
             "new_applicant_for_code": "Applicant had no prior clearance under the correct code",
             "masked": "Words of the correct code's name removed",
             "definitions": "Classification definition as query (description-style)"}
    shown = ev.get("shown_codes_recall", {})
    for key, label in names.items():
        res = ev["results"].get(key)
        if not res:
            continue
        r = res[s]
        best_name, best = max(res.items(), key=lambda kv: kv[1]["top1"])
        rec = shown.get(key, {}).get("recall")
        lines.append(f"| {label} | {r['n']:,} | {pct(r['top1'])} | {pct(r['top5'])} | "
                     f"{pct(res['bm25_class_names']['top1'])} | {pct(best['top1'])} ({best_name}) | "
                     f"{pct(rec) if rec is not None else ''} |")
    lines.append("\nShown codes = the demo's top 5 ranked codes plus its top 3 classification-name matches. "
                 "Hybrid weights and k/alpha were tuned on 2023 decisions against a pre-2023 index; the "
                 "tuned classification-match weight was 0, so the shipped ranking is the BM25 vote alone.")
    par = ROOT / "results" / "parity.json"
    lat = ROOT / "results" / "latency.json"
    if par.exists() or lat.exists():
        lines += ["", "| Check | Result |", "|---|---|"]
    if par.exists():
        p = json.loads(par.read_text())
        lines.append(f"| TypeScript engine on the same test set | top-1 {pct(p['typescript']['top1'])}, "
                     f"same top code as Python {pct(p['agreement_with_python']['top1_same'])} |")
    if lat.exists():
        la = json.loads(lat.read_text())
        lines.append(f"| Deployed API latency, {la['n']} sequential requests | p50 {la['client_ms']['p50']} ms, "
                     f"p95 {la['client_ms']['p95']} ms (in-function p50 {la['server_ms']['p50']} ms) |")
    lk = ev["leakage"]
    lines.append(f"\nLeakage check: {pct(lk['exact_name_in_index_share'])} of test device names already appear "
                 f"verbatim in the index and {pct(lk['equals_classification_name_share'])} equal a classification "
                 f"name; {pct(lk['gold_code_absent_from_index_share'])} of test records use a code with no "
                 "pre-2024 clearance (unreachable by neighbour voting).")
    return "\n".join(lines)


def main() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()
    new = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
                 f"<!-- results:start -->\n{render()}\n<!-- results:end -->", text, flags=re.S)
    readme.write_text(new)
    print(render())


if __name__ == "__main__":
    main()
