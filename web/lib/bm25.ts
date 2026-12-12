// Okapi BM25 mirroring src/predicate_finder/bm25.py (Lucene idf, distinct query terms).
import { tokenize } from "./text";

export interface Hit {
  doc: number;
  score: number;
}

export class BM25 {
  readonly nDocs: number;
  private vocab = new Map<string, number>();
  private postDocs: Int32Array[] = [];
  private postW: Float32Array[] = [];

  constructor(docs: readonly string[], k1 = 1.2, b = 0.75) {
    this.nDocs = docs.length;
    const termDocs: number[][] = [];
    const termTf: number[][] = [];
    const dl = new Float64Array(docs.length);
    docs.forEach((doc, i) => {
      const toks = tokenize(doc);
      dl[i] = toks.length;
      const tf = new Map<number, number>();
      for (const t of toks) {
        let j = this.vocab.get(t);
        if (j === undefined) {
          j = this.vocab.size;
          this.vocab.set(t, j);
          termDocs.push([]);
          termTf.push([]);
        }
        tf.set(j, (tf.get(j) ?? 0) + 1);
      }
      for (const [j, n] of tf) {
        termDocs[j].push(i);
        termTf[j].push(n);
      }
    });
    let total = 0;
    for (const v of dl) total += v;
    const avgdl = docs.length ? total / docs.length : 1;
    for (let j = 0; j < termDocs.length; j++) {
      const ds = termDocs[j];
      const df = ds.length;
      const idf = Math.fround(Math.log(1 + (this.nDocs - df + 0.5) / (df + 0.5)));
      const w = new Float32Array(df);
      for (let p = 0; p < df; p++) {
        const tf = termTf[j][p];
        const norm = k1 * (1 - b + (b * dl[ds[p]]) / avgdl);
        w[p] = (idf * tf * (k1 + 1)) / (tf + norm);
      }
      this.postDocs.push(Int32Array.from(ds));
      this.postW.push(w);
    }
  }

  hasTerm(term: string): boolean {
    return this.vocab.has(term);
  }

  /** Top-k documents; ties break on lower document index. */
  search(query: string, k: number): Hit[] {
    const terms = new Set(tokenize(query));
    const acc = new Map<number, number>();
    for (const t of terms) {
      const j = this.vocab.get(t);
      if (j === undefined) continue;
      const ds = this.postDocs[j];
      const ws = this.postW[j];
      for (let p = 0; p < ds.length; p++) acc.set(ds[p], (acc.get(ds[p]) ?? 0) + ws[p]);
    }
    const hits: Hit[] = [];
    for (const [doc, score] of acc) hits.push({ doc, score });
    hits.sort((a, b) => b.score - a.score || a.doc - b.doc);
    return hits.slice(0, k);
  }
}
