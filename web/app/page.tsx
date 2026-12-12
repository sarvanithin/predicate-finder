import Demo from "@/components/Demo";
import Results from "@/components/Results";
import { loadResults, pct } from "@/lib/results";

const REPO = "https://github.com/sarvanithin/predicate-finder";

export default function Page() {
  const { evaluation, parity, latency } = loadResults();
  const s = evaluation?.results.all[evaluation.shipped_method];
  const fresh = evaluation?.results.new_applicant_for_code?.[evaluation.shipped_method];
  return (
    <>
      <header className="site-head">
        <span className="wordmark">Predicate Finder</span>
        <nav>
          <a href="#demo">Search</a>
          <a href="#results">Accuracy</a>
          <a href="#method">Method and limits</a>
          <a href={REPO}>Source</a>
        </nav>
      </header>

      <main>
        <section className="hero" id="demo">
          <h1>Find the FDA product code and the cleared devices that came before yours.</h1>
          <p className="lede">
            Describe a medical device in a sentence. Predicate Finder ranks FDA product codes with their class, 21 CFR
            regulation, review panel and pathway, and lists the most similar cleared 510(k)s as candidate predicates. Every
            field links back to an openFDA record.
            {s && evaluation && (
              <>
                {" "}On {evaluation.protocol.n_test.toLocaleString()} 510(k)s cleared after the index cutoff, it ranks the
                correct code first {pct(s.top1, 0)} of the time and in the top five {pct(s.top5, 0)}
                {fresh && <>, or {pct(fresh.top1, 0)} and {pct(fresh.top5, 0)} when the applicant had never cleared that code before</>}.
              </>
            )}
          </p>
          <Demo />
        </section>

        <section className="section" id="results">
          <h2>How often is the top code right?</h2>
          <Results evaluation={evaluation} parity={parity} latency={latency} />
        </section>

        <section className="section" id="method">
          <h2>Method and limits</h2>
          <div className="prose two-col">
            <div>
              <h3>How a query is answered</h3>
              <ol className="steps">
                <li>Cleared 510(k)s are grouped by device name. Your text is scored against every name with BM25.</li>
                <li>The closest names vote for the product codes they were cleared under, weighted by how close they are.</li>
                <li>The classification record of each code supplies class, regulation, panel and submission type. Pathway is read from that submission type, and a code first created by a De Novo grant links to that grant.</li>
                <li>Candidate predicates are the cleared devices under each code whose names were closest to your text, most recent first among equals.</li>
              </ol>
              <p>
                Nothing is generated. The tool does not write regulatory text; it retrieves and ranks public records, and the scores are
                relative rankings, not probabilities.
              </p>
            </div>
            <div>
              <h3>What it cannot tell you</h3>
              <ul>
                <li>Whether a predicate is actually substantially equivalent. That depends on intended use and technology, which openFDA 510(k) records do not contain.</li>
                <li>Exemption limitations. A code marked 510(k) exempt can still require a submission under the limits in its regulation.</li>
                <li>Novel devices. If nothing similar has been cleared, the ranking still returns the nearest codes; the weak-match flag is the only warning.</li>
                <li>Intended-use phrasing. The test uses device names; longer descriptions were only checked with classification definitions as queries.</li>
                <li>Recent changes. The index is a snapshot of one openFDA export; its date is shown with every result.</li>
              </ul>
              <p className="disclaimer">
                Not regulatory advice. Confirm codes, classification and predicates in the FDA databases and with a qualified
                regulatory professional before relying on them.
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="site-foot">
        <p>
          Data: openFDA device classification and 510(k) bulk downloads, public domain. Independent project, not affiliated with
          the FDA.{" "}
          <a href={REPO}>Code, evaluation scripts and README</a>.
        </p>
      </footer>
    </>
  );
}
