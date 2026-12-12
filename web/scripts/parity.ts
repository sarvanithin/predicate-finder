// Run the TypeScript engine on the Python eval's test queries, using an index built
// with the same time cutoff, and record accuracy, agreement and in-process latency.
//   python scripts/build_index.py --cutoff 2024-01-01 --out data/cache/index-pre2024.json.gz
//   npm run parity
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Engine } from "../lib/engine";
import { readIndex } from "../lib/load";

interface ParityInput {
  cutoff: string;
  method: string;
  queries: string[];
  gold: string[];
  python_top10: string[][];
}

const root = join(import.meta.dirname, "..", "..");
const input = JSON.parse(readFileSync(join(root, "data/cache/parity_queries.json"), "utf8")) as ParityInput;
const t0 = performance.now();
const engine = new Engine(readIndex(join(root, "data/cache/index-pre2024.json.gz")));
const buildMs = performance.now() - t0;

const pct = (xs: number[], p: number) => {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
};
let top1 = 0, top5 = 0, mrr = 0, agree1 = 0, jac5 = 0;
const times: number[] = [];
input.queries.forEach((q, i) => {
  const t = performance.now();
  const { ranked } = engine.rank(q, 10, true);
  const codes = ranked.map((r) => engine.index.codes[r.code].c);
  engine.search(q, 5); // full API work incl. predicates, for latency
  times.push(performance.now() - t);
  const pos = codes.indexOf(input.gold[i]);
  if (pos === 0) top1++;
  if (pos >= 0 && pos < 5) top5++;
  if (pos >= 0) mrr += 1 / (pos + 1);
  const py = input.python_top10[i];
  if (py[0] === codes[0]) agree1++;
  const a = new Set(codes.slice(0, 5)), b = new Set(py.slice(0, 5));
  jac5 += [...a].filter((x) => b.has(x)).length / new Set([...a, ...b]).size;
});
const n = input.queries.length;
const r4 = (x: number) => Math.round(x * 10000) / 10000;
const out = {
  generated_at: new Date().toISOString(),
  method: input.method,
  cutoff: input.cutoff,
  n,
  typescript: { top1: r4(top1 / n), top5: r4(top5 / n), mrr: r4(mrr / n) },
  agreement_with_python: { top1_same: r4(agree1 / n), top5_jaccard: r4(jac5 / n) },
  in_process_ms: {
    index_build: Math.round(buildMs),
    p50: Math.round(pct(times, 50) * 10) / 10,
    p95: Math.round(pct(times, 95) * 10) / 10,
  },
};
writeFileSync(join(root, "results/parity.json"), JSON.stringify(out, null, 2) + "\n");
console.log(JSON.stringify(out, null, 2));
