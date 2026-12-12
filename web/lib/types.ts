// Shapes of the shipped index (scripts/build_index.py) and the API response.

export interface CodeRow {
  c: string; // product code
  n: number; // cleared 510(k)s in the index with this code
  dn: [string, string, string] | null; // earliest De Novo grant: number, date, requester
  name?: string;
  def?: string;
  cls?: string;
  reg?: string;
  panel?: string;
  spec?: string;
  sub?: string;
  imp?: number;
  ls?: number;
  tp?: number;
}

export interface IndexParams {
  k1: number;
  b: number;
  knn_k: number;
  alpha: number;
  class_strong: number; // classification-match weight when the nearest 510(k) name overlaps well
  class_weak: number; // ... and when it does not
  class_threshold: number;
  class_k: number;
  prior_eps: number;
}

export interface RawIndex {
  version: number;
  source: {
    export_date: string;
    download_date: string;
    cutoff: string | null;
    n_records: number;
    n_codes: number;
    max_decision_date: string | null;
  };
  params: IndexParams;
  codes: CodeRow[];
  applicants: string[];
  records: { k: string[]; d: number[]; name: string[]; app: number[]; code: number[]; dc: string[] };
}

export interface Predicate {
  k_number: string;
  device_name: string;
  applicant: string;
  decision_date: string;
  decision_code: string;
  basis: "similar_name" | "recent_in_code";
  similarity: number | null; // BM25 score relative to the best neighbour, 0..1
  url: string;
}

export interface Pathway {
  label: string;
  basis: string;
  de_novo: { number: string; date: string; requester: string; url: string } | null;
}

export interface CodeResult {
  rank: number;
  product_code: string;
  score: number; // fused score relative to the top result, 0..1 (not a probability)
  device_name: string | null;
  definition: string | null;
  device_class: string | null;
  device_class_label: string | null;
  regulation_number: string | null;
  regulation_url: string | null;
  review_panel: string | null;
  review_panel_name: string | null;
  pathway: Pathway;
  flags: { implant: boolean; life_sustaining: boolean; third_party_review: boolean };
  cleared_in_index: number;
  evidence: { neighbour_vote: number; classification_match: number };
  classification_url: string;
  predicates: Predicate[];
}

export interface ClassMatch {
  product_code: string;
  device_name: string;
  device_class_label: string | null;
  regulation_number: string | null;
  review_panel: string | null;
  review_panel_name: string | null;
  pathway: string;
  score: number; // BM25 score relative to the best classification-name match, 0..1
  classification_url: string;
}

export interface SearchResponse {
  query: string;
  tokens: string[];
  weak_match: boolean;
  took_ms: number;
  index: RawIndex["source"];
  results: CodeResult[];
  classification_matches: ClassMatch[];
  disclaimer: string;
}
