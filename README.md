# Predicate Finder

Describe a medical device in plain words and get ranked FDA product codes, device class, 21 CFR regulation, review panel, likely pathway and the most similar cleared 510(k)s as candidate predicates, every field traced to a public openFDA record.

**Live demo:** https://predicate-finder-rho.vercel.app

> Not regulatory advice. The tool retrieves and ranks public records by text similarity. Confirm product codes, classification and predicates with the FDA databases and a qualified regulatory professional.

## Results

All numbers below are written by `scripts/eval.py`, `web/scripts/parity.ts` and `scripts/latency.py` into `results/*.json`, and this table is rendered from those files by `scripts/report.py`.

<!-- results:start -->
Test set: 9,446 510(k)s decided on or after 2024-01-01, queried by device name; index: 166,009 510(k)s decided before 2024-01-01. 95% bootstrap intervals in brackets.

| Method | Top-1 code | Top-3 | Top-5 | MRR | Panel top-1 | Class acc. |
|---|---|---|---|---|---|---|
| Most frequent code (baseline) | 2.4% [2.1 to 2.7] | 5.9% | 6.8% | 0.045 | 13.9% | 95.2% |
| BM25 on classification names + definitions | 8.9% [8.4 to 9.5] | 16.8% | 20.6% | 0.139 | 37.1% | 60.9% |
| BM25 on classification names only | 9.3% [8.7 to 9.9] | 17.1% | 20.0% | 0.140 | 34.3% | 62.4% |
| Keyword match on classification names (baseline) | 11.1% [10.5 to 11.7] | 19.1% | 21.9% | 0.158 | 36.6% | 69.0% |
| MiniLM embedding neighbour vote | 59.5% [58.5 to 60.6] | 70.6% | 73.9% | 0.657 | 78.3% | 94.4% |
| Char n-gram TF-IDF neighbour vote | 59.7% [58.6 to 60.7] | 71.5% | 75.1% | 0.662 | 77.5% | 94.5% |
| **Shipped: BM25 neighbour vote over 510(k) names** | 61.1% [60.1 to 62.1] | 73.5% | 76.5% | 0.677 | 79.1% | 95.9% |
| BM25 vote + gated classification-name match (tuned weight 0) | 61.1% [60.1 to 62.1] | 73.5% | 76.5% | 0.677 | 79.1% | 95.9% |
| BM25 + char n-grams | 61.7% [60.8 to 62.7] | 73.8% | 77.1% | 0.683 | 80.0% | 95.3% |
| BM25 + MiniLM | 62.8% [61.8 to 63.8] | 74.1% | 77.0% | 0.690 | 81.1% | 95.6% |
| BM25 + char n-grams + MiniLM | 63.1% [62.1 to 64.1] | 74.4% | 77.7% | 0.693 | 81.5% | 95.7% |

| Query set | n | Shipped top-1 | Shipped top-5 | Class-name match top-1 | Best offline top-1 | Shown codes contain answer |
|---|---|---|---|---|---|---|
| All test 510(k)s | 9,446 | 61.1% | 76.5% | 9.3% | 63.1% (hybrid_all) | 78.1% |
| Device name never seen in index | 8,269 | 57.1% | 73.9% | 9.4% | 59.3% (hybrid_all) |  |
| Exact device name already in index | 1,176 | 89.0% | 95.0% | 8.5% | 89.9% (char_knn) |  |
| Applicant had no prior clearance under the correct code | 4,956 | 45.2% | 63.3% | 10.3% | 47.4% (hybrid_bm25_dense) |  |
| Words of the correct code's name removed | 9,419 | 52.5% | 69.2% | 0.9% | 53.3% (hybrid_all) |  |
| Classification definition as query (description-style) | 1,193 | 12.2% | 24.0% | 54.4% | 54.4% (bm25_class_names) | 70.8% |

Shown codes = the demo's top 5 ranked codes plus its top 3 classification-name matches. Hybrid weights and k/alpha were tuned on 2023 decisions against a pre-2023 index; the tuned classification-match weight was 0, so the shipped ranking is the BM25 vote alone.

| Check | Result |
|---|---|
| TypeScript engine on the same test set | top-1 61.1%, same top code as Python 99.9% |
| Deployed API latency, 200 sequential requests | p50 159.7 ms, p95 418.4 ms (in-function p50 1.0 ms) |

Leakage check: 12.4% of test device names already appear verbatim in the index and 0.1% equal a classification name; 3.3% of test records use a code with no pre-2024 clearance (unreachable by neighbour voting).
<!-- results:end -->

## How it works

```mermaid
flowchart LR
    Q[Device description] --> T[Tokenize: lowercase, stopwords, plural folding]
    T --> B[BM25 over 159k distinct cleared 510k device names]
    T --> C[BM25 over 7.1k classification device names]
    B --> V[Top neighbours vote for their product codes]
    V --> R[Ranked product codes]
    C --> L[Classification-name matches, shown as a second list]
    R --> M[Join classification record: class, 21 CFR, panel, submission type, De Novo origin]
    R --> P[Candidate predicates: closest-named clearances under each code]
```

- **Neighbour vote (the ranking).** 510(k)s are grouped by normalized device name. The query is scored against every name with BM25, and the top `k` names vote for the product codes they were cleared under, each vote weighted by `(score / best score) ^ alpha`. `k` and `alpha` were tuned on 2023 decisions against a pre-2023 index (`results/eval.json` → `params`).
- **Classification-name matches (second list).** BM25 over the official product-code names. The tuner was also allowed to fuse this into the vote, gated by how well the nearest 510(k) name overlaps the query; on device-name queries the best weight was 0, so the ranking is the vote alone. On description-style queries (classification definitions) the name match is much stronger than the vote, so the demo shows its top 3 beside the ranking instead of mixing them in.
- **Pathway** is read from the classification record's `submission_type_id` (1 = 510(k), 2 = PMA, 3 = Contact FDA, 4 = 510(k) exempt, as documented in the openFDA field spec) and device class F (HDE). Undocumented ids are shown as "Not stated". If a code has a De Novo grant in the 510(k) file (`decision_code = DENG`), the earliest grant is linked as the code's origin.
- **Predicates** are the clearances under each ranked code whose names were nearest to the query (most recent first among equal names), linked to `https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID=<K>`. If none of the neighbours carry that code, the most recent clearances under it are shown and labelled as such.
- **Weak-match flag.** The API marks a query as weak when the query and the closest cleared device name share less than half of either's words. `results/eval.json` → `weak_match` reports accuracy on each side of that rule.

Character n-gram TF-IDF and MiniLM (`all-MiniLM-L6-v2`) neighbour votes and their fusions were evaluated offline. They add about two points of top-1 accuracy but need an embedding model and roughly 230 MB of float32 vectors (or a large n-gram matrix) at query time, against a 4.3 MB gzipped index for BM25, so only BM25 ships. The deployed engine is a TypeScript port of the Python method, checked against it on the full test set (`results/parity.json`).

## Reproduce

```bash
git clone https://github.com/sarvanithin/predicate-finder && cd predicate-finder
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python scripts/download.py          # ~250 MB zip, ~1.6 GB JSON into data/raw (gitignored)
.venv/bin/python scripts/eval.py              # writes results/eval.json (~10 min on a laptop, MiniLM on CPU/MPS)
.venv/bin/python scripts/build_index.py       # writes web/data/index.json.gz with the tuned parameters
.venv/bin/python scripts/build_index.py --cutoff 2024-01-01 --out data/cache/index-pre2024.json.gz
cd web && npm ci && npm run parity && cd ..   # TypeScript engine on the same test set -> results/parity.json
.venv/bin/python scripts/report.py            # re-render the tables above

# tests
.venv/bin/python -m pytest -q tests
cd web && npm test && npm run build
```

`scripts/eval.py --retrievers bm25` skips the char n-gram and MiniLM runs and finishes in about a minute. The download is pinned only by date: openFDA refreshes weekly, so a later download gives slightly different counts.

## Dataset and license

| | |
|---|---|
| Source | openFDA bulk downloads, https://open.fda.gov/data/downloads/ (manifest https://api.fda.gov/download.json) |
| Files | `device/510k/device-510k-0001-of-0001.json.zip`, `device/classification/device-classification-0001-of-0001.json.zip` |
| License | Public domain (CC0), https://open.fda.gov/license/ |
| openFDA export date | 2026-12-07 |
| Downloaded | 2026-12-12 |
| Rows | 176,902 510(k) records (175,455 with product code, name and decision date); 7,106 product codes |

openFDA's own disclaimer applies: do not rely on openFDA to make decisions regarding medical care; records are unvalidated.

## Limitations

- **Names, not intended use.** openFDA 510(k) records carry no indications-for-use text, so the test queries are device names. Free-text descriptions in the demo are a different distribution. The only proxy measured is classification definitions as queries, where the neighbour vote drops to about 12% top-1 and the classification-name list carries the result. FDA definitions reuse the vocabulary of FDA code names, so that proxy likely flatters the name list.
- **Repeat applicants make the task easier.** About 48% of test 510(k)s come from a company that already had a clearance under the same code; for first-time applicants top-1 falls to about 45%.
- **Neighbour voting cannot predict codes with no prior clearance.** 3.3% of test records use a code that had no clearance before 2024.
- **Device-class accuracy is uninformative** on 510(k) data: always answering Class II already scores about 95%.
- **Some test names repeat earlier names** (often the same company re-clearing a device). Results are reported separately for seen and never-seen names.
- **Pathway is a lookup, not a determination.** Exemption limits, special controls and whether a device is actually substantially equivalent are not modelled.
- **Cold starts.** A fresh serverless instance rebuilds the BM25 index from the shipped records before answering (about 1.2 s in process on a laptop, `results/parity.json`), so the first request after idle is noticeably slower than the warm latency in the table.
- **The classification file is a 2026 snapshot**, so codes created after 2024 are visible to the classification matcher during the test.

## Project structure

```
scripts/download.py        fetch openFDA bulk files into data/raw
scripts/eval.py            time-split evaluation of every method -> results/eval.json
scripts/build_index.py     compact index for the web engine -> web/data/index.json.gz
scripts/latency.py         deployed API latency -> results/latency.json
scripts/report.py          render README tables from results/*.json
src/predicate_finder/      tokenizer, BM25, retrievers, voting, metrics, experiment harness
tests/                     pytest suite (+ golden tokenizer vectors shared with the TypeScript tests)
web/lib/                   TypeScript engine: tokenizer, BM25, ranking, predicates, validation
web/app/api/search/        GET/POST /api/search?q=...&k=5
web/components/            demo and results views (results read from web/data/results/*.json)
web/scripts/parity.ts      run the TypeScript engine on the Python test set -> results/parity.json
```

API example:

```bash
curl -s 'https://predicate-finder-rho.vercel.app/api/search?q=wearable%20ecg%20patch&k=3'
```
