import { statSync } from "node:fs";
import { join } from "node:path";
import { METHOD_LABELS, pct, type EvalResults, type Latency, type MethodRow, type Parity } from "@/lib/results";

function indexMegabytes(): string {
  try {
    return (statSync(join(process.cwd(), "data", "index.json.gz")).size / 1e6).toFixed(1);
  } catch {
    return "?";
  }
}

const VARIANTS: { key: keyof EvalResults["results"]; label: string; note: string }[] = [
  { key: "all", label: "All held-out 510(k)s", note: "Query is the device name as submitted." },
  { key: "novel_names", label: "Names never seen before", note: "Exact name absent from the index and from classification names." },
  { key: "seen_names", label: "Names already in the index", note: "The same name was cleared before the cutoff, often by the same company." },
  { key: "new_applicant_for_code", label: "Applicant new to the code", note: "The applicant had no clearance under the correct code before 2024." },
  { key: "masked", label: "Code words removed", note: "Every word shared with the correct code's classification name is deleted from the query." },
  { key: "definitions", label: "Definition text as query", note: "Each code's classification definition used as a description-style query. Not used for tuning." },
];

function MethodChart({ rows, shipped }: { rows: [string, MethodRow][]; shipped: string }) {
  return (
    <figure className="chart">
      <figcaption>
        <span className="legend"><i className="sw sw-top1" /> Correct code ranked first</span>
        <span className="legend"><i className="sw sw-top5" /> Correct code in top five</span>
        <span className="legend"><i className="sw sw-ci" /> 95% bootstrap interval</span>
      </figcaption>
      <div className="bars" role="table" aria-label="Product-code accuracy by method">
        {rows.map(([name, r]) => (
          <div
            key={name}
            className={`bar-row${name === shipped ? " is-shipped" : ""}`}
            role="row"
            tabIndex={0}
            title={`${METHOD_LABELS[name] ?? name}\nTop-1 ${pct(r.top1)} (95% CI ${pct(r.top1_ci95[0])} to ${pct(r.top1_ci95[1])})\nTop-3 ${pct(r.top3)}, top-5 ${pct(r.top5)}, MRR ${r.mrr.toFixed(3)}\nPanel top-1 ${pct(r.panel_top1)}, class ${pct(r.class_acc)}`}
          >
            <span className="bar-label" role="rowheader">{METHOD_LABELS[name] ?? name}</span>
            <span className="bar-track" role="cell" aria-label={`top-1 ${pct(r.top1)}, top-5 ${pct(r.top5)}`}>
              <span className="bar bar-top5" style={{ width: `${r.top5 * 100}%` }} />
              <span className="bar bar-top1" style={{ width: `${r.top1 * 100}%` }} />
              <span className="ci" style={{ left: `${r.top1_ci95[0] * 100}%`, width: `${(r.top1_ci95[1] - r.top1_ci95[0]) * 100}%` }} />
            </span>
            <span className="bar-value" role="cell">
              {pct(r.top1)} <span className="muted">/ {pct(r.top5)}</span>
            </span>
          </div>
        ))}
      </div>
    </figure>
  );
}

export default function Results({ evaluation, parity, latency }: { evaluation: EvalResults | null; parity: Parity | null; latency: Latency | null }) {
  if (!evaluation) return <p className="notice">Evaluation results have not been generated yet. Run scripts/eval.py.</p>;
  const ev = evaluation;
  const shipped = ev.shipped_method;
  const all = ev.results.all;
  const rows = Object.entries(all).sort((a, b) => b[1].top1 - a[1].top1);
  const s = all[shipped];
  const best = rows[0];
  const panels = ev.per_panel.filter((p) => p.n >= 20);
  return (
    <>
      <div className="prose">
        <p>
          The index holds {ev.protocol.n_index_records.toLocaleString()} 510(k) records decided before 2024. The test set is every
          one of the {ev.protocol.n_test.toLocaleString()} 510(k)s decided from January 2024 on, queried by device name alone, so the
          tool never sees the answer&apos;s own record. Hyper-parameters were tuned on 2023 decisions against a pre-2023 index and then frozen.
        </p>
      </div>

      <h3 className="fig-title">Product-code accuracy by method, {ev.protocol.n_test.toLocaleString()} held-out 510(k)s</h3>
      <MethodChart rows={rows} shipped={shipped} />
      <p className="fig-note">
        The shipped method ranks the correct code first {pct(s.top1)} of the time (MRR {s.mrr.toFixed(3)}). The best offline
        combination, {METHOD_LABELS[best[0]] ?? best[0]}, reaches {pct(best[1].top1)}, {((best[1].top1 - s.top1) * 100).toFixed(1)} points
        more, but it needs an embedding model and {((ev.protocol.n_index_names * 384 * 4) / 1e6).toFixed(0)} MB of float32 vectors at query time;
        the shipped index is a {indexMegabytes()} MB gzipped file. Adding classification-name matching to the vote did not help on
        device names (tuned weight {ev.params.cls?.strong ?? 0} for good neighbour matches, {ev.params.cls?.weak ?? 0} otherwise).
        The review panel of the top code is right {pct(s.panel_top1)} of the time. Device class is right {pct(s.class_acc)}, but
        always answering Class II already scores {pct(all.majority.class_acc)}, so class accuracy says little on 510(k) data.
      </p>

      <h3 className="fig-title">Harder query sets</h3>
      <div className="table-wrap">
        <table className="data">
          <thead>
            <tr>
              <th scope="col">Query set</th>
              <th scope="col" className="num">Queries</th>
              <th scope="col" className="num">Shipped top-1</th>
              <th scope="col" className="num">Shipped top-5</th>
              <th scope="col" className="num">Best of all methods, top-1</th>
              <th scope="col" className="num">Keyword baseline top-1</th>
            </tr>
          </thead>
          <tbody>
            {VARIANTS.map(({ key, label, note }) => {
              const res = ev.results[key];
              if (!res) return null;
              const main = res[shipped] ?? res.bm25_knn;
              const bestOff = Object.entries(res).sort((a, b) => b[1].top1 - a[1].top1)[0];
              return (
                <tr key={key}>
                  <th scope="row">
                    {label}
                    <span className="basis">{note}{!res[shipped] && " Classification matching is excluded here, so the BM25 vote is shown."}</span>
                  </th>
                  <td className="num">{main.n.toLocaleString()}</td>
                  <td className="num">{pct(main.top1)}</td>
                  <td className="num">{pct(main.top5)}</td>
                  <td className="num" title={METHOD_LABELS[bestOff[0]] ?? bestOff[0]}>{pct(bestOff[1].top1)}</td>
                  <td className="num">{res.keyword_class ? pct(res.keyword_class.top1) : "excluded"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {ev.shown_codes_recall && (
        <p className="fig-note">
          Device names and descriptions behave differently. On definition text the neighbour vote finds the right code first only{" "}
          {pct(ev.results.definitions[shipped]?.top1)} of the time, while matching classification names does far better. The demo
          therefore shows both lists: the correct code is among the codes shown for {pct(ev.shown_codes_recall.all.recall)} of
          device-name queries and {pct(ev.shown_codes_recall.definitions.recall)} of definition queries.
        </p>
      )}

      <h3 className="fig-title">Shipped method by review panel</h3>
      <div className="table-wrap">
        <table className="data panels">
          <thead>
            <tr>
              <th scope="col">Panel</th>
              <th scope="col" className="num">Test 510(k)s</th>
              <th scope="col">Top-1</th>
              <th scope="col" className="num">Top-5</th>
            </tr>
          </thead>
          <tbody>
            {panels.map((p) => (
              <tr key={p.panel}>
                <th scope="row">{p.specialty || p.panel} <span className="mono muted">{p.panel}</span></th>
                <td className="num">{p.n.toLocaleString()}</td>
                <td>
                  <span className="inline-bar" aria-hidden="true"><span style={{ width: `${p.top1 * 100}%` }} /></span>
                  <span className="inline-val">{pct(p.top1)}</span>
                </td>
                <td className="num">{pct(p.top5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3 className="fig-title">Checks</h3>
      <dl className="checks">
        <div>
          <dt>Exact-name leakage</dt>
          <dd>{pct(ev.leakage.exact_name_in_index_share)} of test names already exist in the index; {pct(ev.leakage.equals_classification_name_share, 2)} equal a classification name. Results for both groups are reported separately above.</dd>
        </div>
        <div>
          <dt>Codes the index cannot know</dt>
          <dd>{pct(ev.leakage.gold_code_absent_from_index_share)} of test 510(k)s use a product code with no clearance before 2024.</dd>
        </div>
        {ev.weak_match.map((w) => (
          <div key={w.bucket}>
            <dt>{w.bucket.startsWith("weak") ? "When the demo says weak match" : "When the match is not flagged"}</dt>
            <dd>{pct(w.share)} of test queries; top-1 {pct(w.top1)}, top-5 {pct(w.top5)}.</dd>
          </div>
        ))}
        <div>
          <dt>Python and TypeScript agree</dt>
          <dd>
            {parity
              ? `The deployed TypeScript engine, run on the same ${parity.n.toLocaleString()} queries with a pre-2024 index, scores ${pct(parity.typescript.top1)} top-1 and picks the same top code as the Python evaluation ${pct(parity.agreement_with_python.top1_same)} of the time.`
              : "Not measured yet."}
          </dd>
        </div>
        <div>
          <dt>API latency</dt>
          <dd>
            {latency
              ? `${latency.n} sequential requests to the deployed API: p50 ${latency.client_ms.p50} ms, p95 ${latency.client_ms.p95} ms end to end; search work inside the function p50 ${latency.server_ms.p50} ms, p95 ${latency.server_ms.p95} ms.`
              : parity
                ? `Not yet measured against the deployed API. In process: p50 ${parity.in_process_ms.p50} ms, p95 ${parity.in_process_ms.p95} ms per query after a ${(parity.in_process_ms.index_build / 1000).toFixed(1)} s index build.`
                : "Not measured yet."}
          </dd>
        </div>
      </dl>
    </>
  );
}
