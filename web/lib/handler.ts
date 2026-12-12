import type { Engine } from "./engine";
import type { SearchResponse } from "./types";
import { validateSearch } from "./validate";

export const DISCLAIMER =
  "Not regulatory advice. Results are retrieved from public openFDA records and ranked by text similarity. " +
  "Confirm product codes, classification and predicates with the FDA databases and a qualified regulatory professional.";

export type HandlerResult = { status: number; body: SearchResponse | { error: string } };

/** Framework-free request handling so it can be unit tested without Next. */
export function handleSearch(engine: Engine, q: unknown, k: unknown): HandlerResult {
  const v = validateSearch(q, k);
  if (!v.ok) return { status: 400, body: { error: v.error } };
  const t0 = performance.now();
  const { results, classMatches, tokens, weak } = engine.search(v.value.q, v.value.k);
  return {
    status: 200,
    body: {
      query: v.value.q,
      tokens,
      weak_match: weak,
      took_ms: Math.round((performance.now() - t0) * 10) / 10,
      index: engine.index.source,
      results,
      classification_matches: classMatches,
      disclaimer: DISCLAIMER,
    },
  };
}
