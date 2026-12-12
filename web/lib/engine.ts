// Search engine over the shipped index. Mirrors the "hybrid_bm25" method in
// src/predicate_finder (BM25 neighbour vote + BM25 classification match).
import { BM25, type Hit } from "./bm25";
import { normalize, tokenize } from "./text";
import type { ClassMatch, CodeResult, CodeRow, Pathway, Predicate, RawIndex } from "./types";

const PMN = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID=";
const DENOVO = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm?ID=";
const PCD = "https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfPCD/classification.cfm?ID=";
const CLASS_LABELS: Record<string, string> = {
  "1": "Class I",
  "2": "Class II",
  "3": "Class III",
  U: "Unclassified",
  N: "Not classified",
  F: "HDE",
};

export interface RankedCode {
  code: number;
  fused: number;
  knn: number;
  cls: number;
}

export interface RankOutput {
  ranked: RankedCode[];
  neighbours: Hit[];
  classHits: Hit[]; // classification-name BM25 hits (doc = position in classCodes)
  tokens: string[];
  coverage: number; // word overlap with the closest cleared device name (max of both shares)
}

export function recordUrl(id: string): string {
  return (id.startsWith("DEN") ? DENOVO : PMN) + encodeURIComponent(id);
}

function isoDate(d: number): string {
  const s = String(d);
  return `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`;
}

export function pathwayFor(row: CodeRow): Pathway {
  const dn = row.dn
    ? { number: row.dn[0], date: row.dn[1], requester: row.dn[2], url: recordUrl(row.dn[0]) }
    : null;
  const sub = row.sub ?? "";
  if (row.cls === "F") return { label: "HDE", basis: "Device class F (HDE) in the classification record", de_novo: dn };
  const map: Record<string, string> = { "1": "510(k)", "2": "PMA", "3": "Contact FDA", "4": "510(k) exempt" };
  if (map[sub]) {
    return { label: map[sub], basis: `Classification submission type ${sub} (${map[sub]})`, de_novo: dn };
  }
  return {
    label: "Not stated",
    basis: sub
      ? `Submission type ${sub} is not documented in the openFDA field spec`
      : "Classification record has no submission type",
    de_novo: dn,
  };
}

export class Engine {
  readonly index: RawIndex;
  private bm25: BM25;
  private classBm25: BM25;
  private classCodes: number[];
  private groupKeys: string[] = [];
  private groupRecs: number[][] = [];
  private codeRecs: number[][];
  private prior: Float64Array;

  constructor(index: RawIndex) {
    this.index = index;
    const { records, codes, params } = index;
    const byKey = new Map<string, number>();
    this.codeRecs = codes.map(() => []);
    for (let i = 0; i < records.k.length; i++) {
      const key = normalize(records.name[i]);
      let g = byKey.get(key);
      if (g === undefined) {
        g = this.groupKeys.length;
        byKey.set(key, g);
        this.groupKeys.push(key);
        this.groupRecs.push([]);
      }
      this.groupRecs[g].push(i);
      this.codeRecs[records.code[i]].push(i);
    }
    this.bm25 = new BM25(this.groupKeys, params.k1, params.b);
    this.classCodes = [];
    const classDocs: string[] = [];
    codes.forEach((row, i) => {
      if (row.name === undefined) return;
      this.classCodes.push(i);
      classDocs.push(row.name);
    });
    this.classBm25 = new BM25(classDocs, params.k1, params.b);
    let maxN = 1;
    for (const r of codes) maxN = Math.max(maxN, r.n);
    this.prior = Float64Array.from(codes, (r) => r.n / maxN);
  }

  get groupCount(): number {
    return this.groupKeys.length;
  }

  /** Rank product codes. With fill=true, pad with the most frequent codes (eval parity). */
  rank(query: string, n: number, fill = false): RankOutput {
    const p = this.index.params;
    const tokens = tokenize(query);
    const neighbours = this.bm25.search(query, p.knn_k);
    const knn = new Map<number, number>();
    if (neighbours.length) {
      const top = neighbours[0].score;
      for (const h of neighbours) {
        const w = Math.pow(h.score / top, p.alpha);
        const recs = this.groupRecs[h.doc];
        for (const r of recs) {
          const c = this.index.records.code[r];
          knn.set(c, (knn.get(c) ?? 0) + w / recs.length);
        }
      }
    }
    const qset = new Set(tokens);
    let coverage = 0;
    if (neighbours.length && qset.size) {
      const near = new Set(tokenize(this.groupKeys[neighbours[0].doc]));
      const shared = [...qset].filter((t) => near.has(t)).length;
      coverage = Math.max(shared / qset.size, near.size ? shared / near.size : 0);
    }
    const classHits = this.classBm25.search(query, p.class_k);
    const weight = coverage >= p.class_threshold ? p.class_strong : p.class_weak;
    const cls = new Map<number, number>();
    if (weight > 0) for (const h of classHits) cls.set(this.classCodes[h.doc], h.score);
    const knnMax = Math.max(0, ...knn.values());
    const clsMax = Math.max(0, ...cls.values());
    const cand = new Set<number>([...knn.keys(), ...cls.keys()]);
    const ranked: RankedCode[] = [];
    for (const c of cand) {
      const kn = knnMax > 0 ? (knn.get(c) ?? 0) / knnMax : 0;
      const cl = clsMax > 0 ? (cls.get(c) ?? 0) / clsMax : 0;
      ranked.push({ code: c, fused: kn + weight * cl + p.prior_eps * this.prior[c], knn: kn, cls: cl });
    }
    if (fill && ranked.length < n) {
      const order = Array.from(this.prior.keys()).sort((a, b) => this.prior[b] - this.prior[a] || a - b);
      for (const c of order) {
        if (ranked.length >= n) break;
        if (!cand.has(c)) ranked.push({ code: c, fused: p.prior_eps * this.prior[c], knn: 0, cls: 0 });
      }
    }
    ranked.sort((a, b) => b.fused - a.fused || a.code - b.code);
    return { ranked: ranked.slice(0, n), neighbours, classHits, tokens, coverage };
  }

  predicates(code: number, neighbours: Hit[], limit: number): Predicate[] {
    const rec = this.index.records;
    const out: Predicate[] = [];
    const seen = new Set<number>();
    const top = neighbours[0]?.score ?? 1;
    const make = (i: number, basis: Predicate["basis"], sim: number | null): Predicate => ({
      k_number: rec.k[i],
      device_name: rec.name[i],
      applicant: this.index.applicants[rec.app[i]] ?? "",
      decision_date: isoDate(rec.d[i]),
      decision_code: rec.dc[i],
      basis,
      similarity: sim,
      url: recordUrl(rec.k[i]),
    });
    for (const h of neighbours) {
      const recs = this.groupRecs[h.doc].filter((i) => rec.code[i] === code);
      recs.sort((a, b) => rec.d[b] - rec.d[a]);
      for (const i of recs) {
        if (out.length >= limit) return out;
        seen.add(i);
        out.push(make(i, "similar_name", Math.round((h.score / top) * 1000) / 1000));
      }
    }
    const recent = this.codeRecs[code];
    for (let j = recent.length - 1; j >= 0 && out.length < limit; j--) {
      if (!seen.has(recent[j])) out.push(make(recent[j], "recent_in_code", null));
    }
    return out;
  }

  classMatches(hits: Hit[], limit: number): ClassMatch[] {
    const top = hits[0]?.score ?? 1;
    return hits.slice(0, limit).map((h) => {
      const row = this.index.codes[this.classCodes[h.doc]];
      return {
        product_code: row.c,
        device_name: row.name ?? "",
        device_class_label: row.cls ? (CLASS_LABELS[row.cls] ?? row.cls) : null,
        regulation_number: row.reg || null,
        review_panel: row.panel || null,
        review_panel_name: row.spec || null,
        pathway: pathwayFor(row).label,
        score: Math.round((h.score / top) * 1000) / 1000,
        classification_url: PCD + encodeURIComponent(row.c),
      };
    });
  }

  search(
    query: string,
    n = 5,
    predicateLimit = 3,
    classLimit = 3,
  ): { results: CodeResult[]; classMatches: ClassMatch[]; tokens: string[]; weak: boolean } {
    const { ranked, neighbours, classHits, tokens, coverage } = this.rank(query, n);
    const best = ranked[0]?.fused ?? 0;
    const results = ranked.map((r, i): CodeResult => {
      const row = this.index.codes[r.code];
      const reg = row.reg || null;
      return {
        rank: i + 1,
        product_code: row.c,
        score: best > 0 ? Math.round((r.fused / best) * 1000) / 1000 : 0,
        device_name: row.name ?? null,
        definition: row.def || null,
        device_class: row.cls ?? null,
        device_class_label: row.cls ? (CLASS_LABELS[row.cls] ?? row.cls) : null,
        regulation_number: reg,
        regulation_url: reg && /^\d+\.\d+$/.test(reg) ? `https://www.ecfr.gov/current/title-21/section-${reg}` : null,
        review_panel: row.panel || null,
        review_panel_name: row.spec || null,
        pathway: pathwayFor(row),
        flags: { implant: row.imp === 1, life_sustaining: row.ls === 1, third_party_review: row.tp === 1 },
        cleared_in_index: row.n,
        evidence: { neighbour_vote: Math.round(r.knn * 1000) / 1000, classification_match: Math.round(r.cls * 1000) / 1000 },
        classification_url: PCD + encodeURIComponent(row.c),
        predicates: this.predicates(r.code, neighbours, predicateLimit),
      };
    });
    return {
      results,
      classMatches: this.classMatches(classHits, classLimit),
      tokens,
      weak: ranked.length === 0 || coverage < 0.5,
    };
  }
}
