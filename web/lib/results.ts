// Read the results JSON written by scripts/eval.py, web/scripts/parity.ts and
// scripts/latency.py (synced into web/data/results). Missing files render as "not measured".
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

export interface MethodRow {
  top1: number; top1_ci95: [number, number];
  top3: number; top5: number; top5_ci95: [number, number];
  mrr: number; mrr_ci95: [number, number];
  panel_top1: number; class_acc: number; n: number;
}

export interface EvalResults {
  generated_at: string;
  protocol: { index: string; queries: string; tuning: string; n_index_records: number; n_index_names: number; n_test: number; n_product_codes: number };
  leakage: { exact_name_in_index_share: number; equals_classification_name_share: number; novel_name_share: number; gold_code_absent_from_index_share: number; masked_empty_dropped: number; applicant_already_cleared_gold_code_share?: number };
  params: {
    knn: Record<string, { k: number; alpha: number }>;
    cls: { strong: number; weak: number; threshold: number };
    fusion: Record<string, { char: number; dense: number }>;
  };
  shipped_method: string;
  deployable_methods: string[];
  results: Record<"all" | "novel_names" | "seen_names" | "new_applicant_for_code" | "masked" | "definitions", Record<string, MethodRow>>;
  weak_match: { bucket: string; share: number; top1: number; top5: number; top1_ci95: [number, number] }[];
  shown_codes_recall: { description: string; all: { recall: number }; definitions: { recall: number } };
  per_panel: { panel: string; n: number; specialty: string; top1: number; top5: number }[];
}

export interface Parity {
  n: number;
  typescript: { top1: number; top5: number; mrr: number };
  agreement_with_python: { top1_same: number; top5_jaccard: number };
  in_process_ms: { index_build: number; p50: number; p95: number };
}

export interface Latency {
  url: string; n: number; measured_at: string;
  client_ms: { p50: number; p95: number };
  server_ms: { p50: number; p95: number };
  cold_start_ms: number | null;
}

function read<T>(name: string): T | null {
  const p = join(process.cwd(), "data", "results", name);
  return existsSync(p) ? (JSON.parse(readFileSync(p, "utf8")) as T) : null;
}

export function loadResults() {
  return {
    evaluation: read<EvalResults>("eval.json"),
    parity: read<Parity>("parity.json"),
    latency: read<Latency>("latency.json"),
  };
}

export const METHOD_LABELS: Record<string, string> = {
  majority: "Most frequent code",
  keyword_class: "Keyword match on classification names",
  bm25_class: "BM25 on classification names and definitions",
  bm25_class_names: "BM25 on classification names",
  bm25_knn: "Shipped: BM25 neighbour vote over cleared 510(k)s",
  char_knn: "Character n-gram TF-IDF neighbour vote",
  dense_knn: "MiniLM embedding neighbour vote",
  hybrid_bm25: "BM25 vote + classification match (tuned weight 0)",
  hybrid_bm25_char: "BM25 + character n-grams",
  hybrid_bm25_dense: "BM25 + MiniLM embeddings",
  hybrid_all: "BM25 + n-grams + MiniLM",
};

export const pct = (x: number | null | undefined, digits = 1) =>
  x === null || x === undefined ? "n/a" : `${(x * 100).toFixed(digits)}%`;
