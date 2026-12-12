import { describe, expect, it } from "vitest";
import { BM25 } from "@/lib/bm25";
import { tokenize } from "@/lib/text";

const DOCS = ["blood glucose meter", "glucose test strip", "angiographic catheter", "catheter catheter guide", "blood pressure cuff"];

function reference(query: string, docs: string[], k1 = 1.2, b = 0.75): number[] {
  const toks = docs.map(tokenize);
  const avg = toks.reduce((s, t) => s + t.length, 0) / toks.length;
  return toks.map((t) => {
    let s = 0;
    for (const q of new Set(tokenize(query))) {
      const df = toks.filter((d) => d.includes(q)).length;
      if (!df) continue;
      const idf = Math.log(1 + (toks.length - df + 0.5) / (df + 0.5));
      const tf = t.filter((x) => x === q).length;
      s += (idf * tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * t.length) / avg));
    }
    return s;
  });
}

describe("BM25", () => {
  const index = new BM25(DOCS);
  it("matches the reference formula", () => {
    for (const q of ["blood glucose", "catheter", "glucose strips"]) {
      const ref = reference(q, DOCS);
      for (const h of index.search(q, 10)) expect(h.score).toBeCloseTo(ref[h.doc], 5);
    }
  });
  it("orders by score then lower doc index", () => {
    expect(index.search("catheter", 5).map((h) => h.doc)).toEqual([3, 2]);
    const tie = new BM25(["alpha beta", "alpha beta", "alpha"]);
    expect(tie.search("beta", 2).map((h) => h.doc)).toEqual([0, 1]);
  });
  it("returns nothing for unknown words and counts repeated terms once", () => {
    expect(index.search("zzz qqq", 5)).toEqual([]);
    expect(index.search("catheter catheter", 5)).toEqual(index.search("catheter", 5));
  });
});
