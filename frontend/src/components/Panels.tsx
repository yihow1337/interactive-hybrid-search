import { useEffect, useState } from "react";
import { api, type DocumentResponse, type Expansion, type LLMResponse, type Metrics, type QueryTerm,
         type SearchResponse, type Suggestion } from "../api";

// ---------------------------------------------------------------------------- pipeline
const STAGES: [string, string, string][] = [
  ["bm25", "BM25", "sparse ranking on the inverted index"],
  ["encode", "Encode query", "BGE-M3 query embedding"],
  ["dense", "FAISS", "nearest document embeddings"],
  ["fuse", "Fuse", "reciprocal rank fusion"],
  ["rerank", "Cross-encoder", "re-scoring the top 50"],
  ["render", "Snippets", "snippets, suggestions, spelling"],
];

export function PipelineStrip({ response }: { response: SearchResponse }) {
  const t = response.timings;
  const label = response.mode === "hybrid" ? "Hybrid (BM25 + dense, RRF)" : response.mode === "dense" ? "Dense" : "BM25";
  return (
    <div className="pipeline">
      <span className="pipeline-summary">
        <strong>{response.results.length}</strong> results · {label}{response.reranked ? " + re-ranking" : ""}
        {response.filtered !== null && <> · {response.filtered} documents match the phrase / Boolean filter</>}
      </span>
      <span className="pipeline-stages">
        {STAGES.filter(([key]) => t[key] !== undefined && (key !== "encode" || response.mode !== "bm25")).map(([key, name, title]) => (
          <span key={key} className="stage" title={title}>
            {name} <b>{t[key] < 10 ? t[key].toFixed(1) : Math.round(t[key])}</b> ms
          </span>
        ))}
        <span className="stage total" title="server time for this request">total <b>{Math.round(t.total)}</b> ms</span>
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------- live metrics
export interface RunRecord { id: number; label: string; metrics: Metrics; ms: number }

function Delta({ now, before }: { now: number; before: number | undefined }) {
  if (before === undefined) return null;
  const diff = now - before;
  if (Math.abs(diff) < 0.00005) return <span className="delta flat">no change</span>;
  return <span className={`delta ${diff > 0 ? "up" : "down"}`}>{diff > 0 ? "▲ +" : "▼ −"}{Math.abs(diff).toFixed(3)}</span>;
}

export function MetricTiles({ metrics, previous, marked }: { metrics: Metrics; previous: Metrics | undefined; marked: number }) {
  return (
    <>
    <div className="tiles" title="This query is a test query of the collection, so the result list can be scored against its relevance judgments.">
      <div className="tile">
        <div className="tile-label">nDCG@10</div>
        <div className="tile-value">{metrics["ndcg@10"].toFixed(3)}</div>
        <Delta now={metrics["ndcg@10"]} before={previous?.["ndcg@10"]} />
      </div>
      <div className="tile">
        <div className="tile-label">Average precision</div>
        <div className="tile-value">{metrics.ap.toFixed(3)}</div>
        <Delta now={metrics.ap} before={previous?.ap} />
      </div>
      <div className="tile">
        <div className="tile-label">Relevant in top 10</div>
        <div className="tile-value">{metrics.relevant_in_top10}</div>
      </div>
      <div className="tile">
        <div className="tile-label">Relevant found (top 100)</div>
        <div className="tile-value">{metrics.relevant_found}<span className="tile-of"> of {metrics.relevant_total}</span></div>
      </div>
    </div>
    {marked > 0 && (
      <p className="hint tiles-note">
        These scores count the {marked} document{marked === 1 ? "" : "s"} you marked relevant, which now rank near the top by
        design. The Evaluation tab measures feedback on the documents not shown before (residual collection).
      </p>
    )}
    </>
  );
}

export function RunHistory({ runs }: { runs: RunRecord[] }) {
  if (runs.length < 2) return null;
  return (
    <section className="card">
      <h3>Runs for this query</h3>
      <p className="hint">Every change of the settings, the query or the feedback is one run.</p>
      <table className="runs">
        <thead><tr><th>Run</th><th>nDCG@10</th><th>AP</th><th>ms</th></tr></thead>
        <tbody>
          {runs.map((run, i) => (
            <tr key={run.id} className={i === runs.length - 1 ? "current" : ""}>
              <td>{run.label}</td>
              <td>{run.metrics["ndcg@10"].toFixed(3)}</td>
              <td>{run.metrics.ap.toFixed(3)}</td>
              <td>{Math.round(run.ms)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

// ---------------------------------------------------------------------------- query expansion
interface ExpansionProps {
  rm3: Suggestion[];
  llm: { loading: boolean; data: LLMResponse | null };
  accepted: Expansion[];
  maxTerms: number;
  onToggle: (s: Suggestion) => void;
}

function Chips({ items, accepted, full, onToggle }: {
  items: Suggestion[]; accepted: Expansion[]; full: boolean; onToggle: (s: Suggestion) => void;
}) {
  return (
    <div className="chips">
      {items.map((s) => {
        const on = accepted.some((a) => a.text === s.text);
        return (
          <button key={`${s.source}:${s.text}`} type="button" className={`chip${on ? " on" : ""}`}
                  aria-pressed={on} disabled={!on && full}
                  title={`${on ? "Remove from" : "Add to"} the query · weight ${s.weight.toFixed(2)} · in ${s.df} documents`}
                  onClick={() => onToggle(s)}>
            <span aria-hidden="true">{on ? "✓" : "+"}</span> {s.text}
            <span className="chip-weight">{s.weight.toFixed(2)}</span>
          </button>
        );
      })}
    </div>
  );
}

export function ExpansionPanel({ rm3, llm, accepted, maxTerms, onToggle }: ExpansionProps) {
  const full = accepted.length >= maxTerms;
  // accepted terms stay visible even when a new result list no longer suggests them
  const kept = (source: string, items: Suggestion[]) => [
    ...accepted.filter((a) => a.source === source && !items.some((s) => s.text === a.text))
      .map((a) => ({ text: a.text, term: a.text, source: source as "rm3" | "llm", weight: a.weight, df: 0 })),
    ...items,
  ];
  const rm3Items = kept("rm3", rm3);
  const llmItems = kept("llm", llm.data?.suggestions ?? []);
  return (
    <section className="card">
      <h3>Query expansion</h3>
      <p className="hint">
        Suggested terms — click to add one to the query, click again to remove it.
        Added terms weigh less than your own words ({accepted.length} of at most {maxTerms} used).
      </p>
      <h4>From the top results <span className="tag">RM3 pseudo relevance feedback</span></h4>
      {rm3Items.length ? <Chips items={rm3Items} accepted={accepted} full={full} onToggle={onToggle} />
        : <p className="empty">No suggestions for this result list.</p>}
      <h4>From the LLM <span className="tag">{llm.data?.model ?? "local model"}</span></h4>
      {llm.loading ? <p className="empty">Asking the language model …</p>
        : llm.data && !llm.data.available ? <p className="empty">The LLM is not available (is Ollama running?).</p>
        : llmItems.length ? <Chips items={llmItems} accepted={accepted} full={full} onToggle={onToggle} />
        : <p className="empty">{llm.data ? "The model proposed no term that occurs in this collection." : "—"}</p>}
    </section>
  );
}

// ---------------------------------------------------------------------------- weighted query
const KIND_LABEL: Record<QueryTerm["kind"], string> = {
  query: "your query", expansion: "accepted suggestion", feedback: "added by feedback",
};

export function QueryVector({ terms, mode }: { terms: QueryTerm[]; mode: string }) {
  if (!terms.length) return null;
  const kinds = Array.from(new Set(terms.map((t) => t.kind)));
  return (
    <section className="card">
      <h3>Sparse query vector</h3>
      <p className="hint">
        The weighted terms sent to BM25{mode === "dense" ? " (not used in dense-only mode)" : ""}.
        Relevance feedback re-weights them and adds terms from the documents you marked.
      </p>
      <div className="qv-legend">
        {kinds.map((kind) => <span key={kind}><span className={`qv-key ${kind}`} /> {KIND_LABEL[kind]}</span>)}
      </div>
      <div className="qv">
        {terms.map((t) => (
          <div key={t.term} className="qv-row" title={`index term "${t.term}" · in ${t.df} documents · ${KIND_LABEL[t.kind]}`}>
            <span className="qv-term">{t.text}</span>
            <span className="qv-track"><span className={`qv-bar ${t.kind}`} style={{ width: `${Math.max(t.weight * 100, 1.5)}%` }} /></span>
            <span className="qv-weight">{t.weight.toFixed(2)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------- document
export function DocModal({ collection, docId, onClose }: { collection: string; docId: number; onClose: () => void }) {
  const [doc, setDoc] = useState<DocumentResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    setDoc(null);
    setError(null);
    api.document(collection, docId).then((d) => alive && setDoc(d)).catch((e) => alive && setError(String(e.message ?? e)));
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => { alive = false; window.removeEventListener("keydown", onKey); };
  }, [collection, docId, onClose]);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-label="Document" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="modal-close" onClick={onClose} aria-label="Close">✕</button>
        {error && <p className="error">{error}</p>}
        {!doc && !error && <p className="empty">Loading …</p>}
        {doc && (
          <>
            <h2>{doc.title}</h2>
            <div className="result-meta">
              <span className="docno">{doc.docno}</span>
              <span>doc# {doc.doc_id}</span>
              <span>{doc.n_tokens} index terms</span>
              {doc.url && <span className="docno">{doc.url}</span>}
            </div>
            <div className="modal-text">{doc.text}</div>
          </>
        )}
      </div>
    </div>
  );
}
