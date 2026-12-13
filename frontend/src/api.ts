// Types of the FastAPI responses and the fetch helpers.

export type Mode = "bm25" | "dense" | "hybrid";
export type Mark = "relevant" | "nonrelevant";

export interface CollectionInfo {
  name: string;
  title: string;
  description: string;
  n_docs: number;
  n_terms: number | null;
  avg_doc_len: number;
  has_dense: boolean;
  embed_model: string | null;
  n_test_queries: number;
  samples: string[];
}

export interface Status {
  ready: boolean;
  warm: { encoder: boolean; reranker: boolean; clustering: boolean; error: string | null };
  device: string;
  models: { encoder: string; reranker: string };
  llm: { model: string; available: boolean };
  settings: {
    sparse_k: number; dense_k: number; rrf_k: number; rerank_k: number; cluster_k: number;
    alpha: number; beta: number; gamma: number; max_expansion_terms: number;
  };
}

export interface Segment { t: string; h: boolean }

export interface Result {
  rank: number;
  doc_id: number;
  docno: string;
  title: string;
  url: string;
  snippet: Segment[];
  bm25_rank?: number;
  bm25?: number;
  dense_rank?: number;
  dense?: number;
  rrf?: number;
  ce?: number;
  first_rank?: number;   // rank before the cross-encoder
  mark?: Mark;
  rel?: number;          // relevance grade from the test collection (test queries only)
}

export interface QueryTerm {
  term: string;
  text: string;
  weight: number;
  kind: "query" | "expansion" | "feedback";
  df: number;
}

export interface Suggestion {
  text: string;
  term: string;
  source: "rm3" | "llm";
  weight: number;
  df: number;
}

export interface Metrics {
  qid: string;
  "ndcg@10": number;
  ap: number;
  relevant_in_top10: number;
  relevant_found: number;
  relevant_total: number;
}

export interface SearchResponse {
  collection: string;
  query: string;
  mode: Mode;
  requested_mode: Mode;
  reranked: boolean;
  filtered: number | null;
  results: Result[];
  query_terms: QueryTerm[];
  suggestions: Suggestion[];
  did_you_mean: string | null;
  metrics: Metrics | null;
  feedback: { relevant: number[]; nonrelevant: number[]; alpha: number; beta: number; gamma: number };
  timings: Record<string, number>;
}

export interface Expansion { text: string; weight: number; source: string }

export interface SearchRequest {
  collection: string;
  query: string;
  mode: Mode;
  rerank: boolean;
  expansion: Expansion[];
  relevant: number[];
  nonrelevant: number[];
  alpha: number;
  beta: number;
  gamma: number;
}

export interface Topic { id: number; label: string; words: string[]; size: number }

export interface ClusterResponse {
  topics: Topic[];
  points: { doc_id: number; x: number; y: number; topic: number }[];
  query_points: { kind: "query" | "feedback"; x: number; y: number }[];
  ms: Record<string, number>;
}

export interface LLMResponse {
  available: boolean;
  model: string;
  suggestions: Suggestion[];
  error?: string;
  ms?: number;
}

export interface DocumentResponse {
  doc_id: number; docno: string; url: string; title: string; text: string; n_tokens: number;
}

export interface EvalRun {
  name: string; label: string;
  "ndcg@10": number; map: number; "recall@100": number; queries: number;
  ms: Record<string, number>;
  p_ndcg_vs_bm25: number | null;
}
export interface EvalScores { "ndcg@10": number; map: number; "recall@100": number; queries: number }
export interface EvalFeedback {
  name: string; label: string; judged: number;
  before: EvalScores; after: EvalScores;
  queries: number; queries_with_relevant_marked: number; p_ndcg: number | null;
}
export interface EvalDataset {
  title: string; n_docs: number; n_queries: number; runs: EvalRun[]; feedback: EvalFeedback[];
}
export interface Evaluation {
  available: boolean;
  generated_at?: string;
  settings?: Record<string, any>;
  datasets?: Record<string, EvalDataset>;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(path, init);
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch { /* keep the status text */ }
    throw new Error(detail || `HTTP ${resp.status}`);
  }
  return resp.json() as Promise<T>;
}

function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  return request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export const api = {
  status: () => request<Status>("/api/status"),
  collections: () => request<CollectionInfo[]>("/api/collections"),
  search: (req: SearchRequest, signal?: AbortSignal) => post<SearchResponse>("/api/search", req, signal),
  cluster: (req: Omit<SearchRequest, "mode" | "rerank" | "expansion"> & { doc_ids: number[] }, signal?: AbortSignal) =>
    post<ClusterResponse>("/api/cluster", req, signal),
  llm: (collection: string, query: string, signal?: AbortSignal) =>
    post<LLMResponse>("/api/expand/llm", { collection, query }, signal),
  document: (collection: string, docId: number) =>
    request<DocumentResponse>(`/api/collections/${encodeURIComponent(collection)}/docs/${docId}`),
  evaluation: () => request<Evaluation>("/api/evaluation"),
};
