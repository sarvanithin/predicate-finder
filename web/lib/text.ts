// Port of src/predicate_finder/text.py. Keep the two in lockstep;
// tests/fixtures/tokens.json holds golden vectors both suites check.

const STOPWORDS = new Set(
  `a an and are as at be by for from in into is it its of on or that the this to
  with without use used using device devices system systems`
    .split(/\s+/)
    .filter(Boolean),
);

export function stem(tok: string): string {
  if (tok.length > 4 && tok.endsWith("ies")) return tok.slice(0, -3) + "y";
  if (tok.length > 3 && tok.endsWith("s") && !/(ss|us|is)$/.test(tok)) return tok.slice(0, -1);
  return tok;
}

export function normalize(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

export function tokenize(text: string): string[] {
  const out: string[] = [];
  const norm = normalize(text);
  if (!norm) return out;
  for (const tok of norm.split(" ")) {
    if (STOPWORDS.has(tok)) continue;
    out.push(stem(tok));
  }
  return out;
}
