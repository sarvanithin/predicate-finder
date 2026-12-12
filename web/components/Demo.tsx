"use client";

import { useCallback, useEffect, useState } from "react";
import type { ClassMatch, CodeResult, SearchResponse } from "@/lib/types";

const EXAMPLES = [
  "Wearable ECG patch for ambulatory arrhythmia monitoring",
  "Software that flags suspected intracranial hemorrhage on head CT for radiologist triage",
  "Titanium pedicle screw system for posterior spinal fixation",
  "Hydrophilic coated catheter for intermittent urinary self-catheterization",
  "Home blood glucose meter with test strips",
];

type State =
  | { kind: "idle" }
  | { kind: "loading"; q: string }
  | { kind: "error"; message: string }
  | { kind: "done"; data: SearchResponse };

export default function Demo() {
  const [query, setQuery] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });

  const run = useCallback(async (q: string, push = true) => {
    const text = q.trim();
    if (text.length < 2) {
      setState({ kind: "error", message: "Type at least two characters, for example a device name and what it is used for." });
      return;
    }
    setState({ kind: "loading", q: text });
    if (push) window.history.replaceState(null, "", `?q=${encodeURIComponent(text)}#demo`);
    try {
      const res = await fetch(`/api/search?q=${encodeURIComponent(text)}&k=5`);
      const body = await res.json();
      if (!res.ok) throw new Error(body.error ?? `Search failed with status ${res.status}.`);
      setState({ kind: "done", data: body as SearchResponse });
    } catch (e) {
      setState({ kind: "error", message: e instanceof Error ? e.message : "Search failed. Try again." });
    }
  }, []);

  useEffect(() => {
    const q = new URLSearchParams(window.location.search).get("q");
    if (q) {
      setQuery(q);
      void run(q, false);
    }
  }, [run]);

  return (
    <div className="demo">
      <form
        className="searchbar"
        role="search"
        onSubmit={(e) => {
          e.preventDefault();
          void run(query);
        }}
      >
        <label htmlFor="q" className="visually-hidden">Device name and intended use</label>
        <textarea
          id="q"
          value={query}
          maxLength={500}
          rows={2}
          placeholder="Device name and intended use, e.g. single-use pulse oximeter sensor for adults"
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void run(query);
            }
          }}
        />
        <button type="submit" disabled={state.kind === "loading"}>
          {state.kind === "loading" ? "Searching" : "Find codes"}
        </button>
      </form>
      <div className="examples">
        <span>Try</span>
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            type="button"
            onClick={() => {
              setQuery(ex);
              void run(ex);
            }}
          >
            {ex}
          </button>
        ))}
      </div>

      <div aria-live="polite">
        {state.kind === "error" && <p className="notice notice-error">{state.message}</p>}
        {state.kind === "loading" && <p className="notice">Searching 510(k) records for “{state.q}”.</p>}
        {state.kind === "done" && <ResultList data={state.data} />}
      </div>
    </div>
  );
}

function ResultList({ data }: { data: SearchResponse }) {
  if (data.results.length === 0) {
    return (
      <p className="notice notice-warn">
        No searchable word in your text appears in a cleared 510(k) device name. Describe the device with common
        terms, such as what it is (catheter, software, implant) and where or how it is used.
      </p>
    );
  }
  return (
    <>
      <p className="result-meta">
        {data.results.length} product codes for “{data.query}”, ranked from {data.index.n_records.toLocaleString()} 510(k)
        records (openFDA export {data.index.export_date}) in {data.took_ms} ms.
      </p>
      {data.weak_match && (
        <p className="notice notice-warn">
          Weak match. Your description and the closest cleared device name have less than half of their words in
          common. Rankings like this are right much less often on held-out data, so treat these codes as leads only.
        </p>
      )}
      <ol className="results">
        {data.results.map((r) => (
          <ResultCard key={r.product_code} r={r} />
        ))}
      </ol>
      <ClassMatches matches={data.classification_matches} ranked={data.results.map((r) => r.product_code)} />
      <p className="disclaimer">{data.disclaimer}</p>
    </>
  );
}

function ClassMatches({ matches, ranked }: { matches: ClassMatch[]; ranked: string[] }) {
  if (matches.length === 0) return null;
  return (
    <section className="class-matches" aria-labelledby="cm-title">
      <h3 id="cm-title">Classification names that share your words</h3>
      <p className="basis">
        A second, independent lookup against the official product code names. It helps most when your text reads like a
        description rather than a device name.
      </p>
      <ul>
        {matches.map((m) => (
          <li key={m.product_code}>
            <a href={m.classification_url} target="_blank" rel="noreferrer" className="mono code-sm">{m.product_code}</a>
            <span className="cm-name">
              {m.device_name}
              {ranked.includes(m.product_code) && <span className="basis">Also in the ranking above</span>}
            </span>
            <span className="cm-meta">
              {[m.device_class_label, m.regulation_number && `21 CFR ${m.regulation_number}`, m.pathway].filter(Boolean).join(", ")}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}

function ResultCard({ r }: { r: CodeResult }) {
  return (
    <li className="card">
      <div className="card-tab">
        <a href={r.classification_url} target="_blank" rel="noreferrer" className="code" aria-label={`Product code ${r.product_code} in the FDA classification database`}>
          {r.product_code}
        </a>
        <span className="rank">Rank {r.rank}</span>
        <span className="relscore" title="Fused score relative to the top result. Not a probability.">
          <span className="relbar" style={{ width: `${Math.max(4, r.score * 100)}%` }} />
        </span>
      </div>
      <div className="card-body">
        <h3>{r.device_name ?? "No classification record for this code"}</h3>
        {r.definition &&
          (r.definition.length > 240 ? (
            <details className="definition">
              <summary>{r.definition.slice(0, 220).replace(/\s+\S*$/, "")}… <span className="more">Full definition</span></summary>
              <p>{r.definition}</p>
            </details>
          ) : (
            <p className="definition">{r.definition}</p>
          ))}
        <dl className="facts">
          <div>
            <dt>Device class</dt>
            <dd>{r.device_class_label ?? "Not stated"}</dd>
          </div>
          <div>
            <dt>Regulation</dt>
            <dd>
              {r.regulation_number ? (
                r.regulation_url ? (
                  <a href={r.regulation_url} target="_blank" rel="noreferrer" className="mono">21 CFR {r.regulation_number}</a>
                ) : (
                  <span className="mono">21 CFR {r.regulation_number}</span>
                )
              ) : (
                "None listed"
              )}
            </dd>
          </div>
          <div>
            <dt>Review panel</dt>
            <dd>{r.review_panel_name ? `${r.review_panel_name} (${r.review_panel})` : (r.review_panel ?? "Not stated")}</dd>
          </div>
          <div>
            <dt>Pathway</dt>
            <dd>
              <strong>{r.pathway.label}</strong>
              <span className="basis">{r.pathway.basis}</span>
              {r.pathway.de_novo && (
                <span className="basis">
                  Code created by De Novo{" "}
                  <a href={r.pathway.de_novo.url} target="_blank" rel="noreferrer" className="mono">{r.pathway.de_novo.number}</a>{" "}
                  ({r.pathway.de_novo.date})
                </span>
              )}
            </dd>
          </div>
          <div>
            <dt>Cleared under this code</dt>
            <dd>{r.cleared_in_index.toLocaleString()} records in index</dd>
          </div>
          {(r.flags.implant || r.flags.life_sustaining || r.flags.third_party_review) && (
            <div>
              <dt>Record flags</dt>
              <dd>
                {[r.flags.implant && "Implant", r.flags.life_sustaining && "Life sustaining or supporting", r.flags.third_party_review && "Eligible for third-party review"]
                  .filter(Boolean)
                  .join(", ")}
              </dd>
            </div>
          )}
        </dl>
        {r.predicates.length > 0 && (
          <div className="predicates">
            <h4>
              {r.predicates[0].basis === "similar_name" ? "Candidate predicates, most similar first" : "Most recent clearances under this code"}
            </h4>
            <table>
              <thead>
                <tr>
                  <th scope="col">510(k)</th>
                  <th scope="col">Device</th>
                  <th scope="col">Applicant</th>
                  <th scope="col">Decision</th>
                </tr>
              </thead>
              <tbody>
                {r.predicates.map((p) => (
                  <tr key={p.k_number}>
                    <td>
                      <a href={p.url} target="_blank" rel="noreferrer" className="mono">{p.k_number}</a>
                    </td>
                    <td>
                      {p.device_name}
                      {p.basis === "recent_in_code" && r.predicates[0].basis === "similar_name" && <span className="basis">recent in code</span>}
                    </td>
                    <td>{p.applicant}</td>
                    <td className="nowrap">{p.decision_date}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </li>
  );
}
