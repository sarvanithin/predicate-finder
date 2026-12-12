export const MAX_QUERY_CHARS = 500;
export const MAX_RESULTS = 10;

export interface SearchInput {
  q: string;
  k: number;
}

export type Validation = { ok: true; value: SearchInput } | { ok: false; error: string };

/** Validate untrusted input from the query string or JSON body. */
export function validateSearch(q: unknown, k: unknown): Validation {
  if (typeof q !== "string") return { ok: false, error: "q must be a string" };
  const query = q.replace(/\s+/g, " ").trim();
  if (query.length < 2) return { ok: false, error: "q must be at least 2 characters" };
  if (query.length > MAX_QUERY_CHARS) return { ok: false, error: `q must be at most ${MAX_QUERY_CHARS} characters` };
  let n = 5;
  if (k !== undefined && k !== null && k !== "") {
    const parsed = typeof k === "number" ? k : typeof k === "string" && /^\d+$/.test(k) ? Number(k) : NaN;
    if (!Number.isInteger(parsed) || parsed < 1 || parsed > MAX_RESULTS) {
      return { ok: false, error: `k must be an integer from 1 to ${MAX_RESULTS}` };
    }
    n = parsed;
  }
  return { ok: true, value: { q: query, k: n } };
}
