import { useEffect, useState } from "react";
import { api, type EvalDataset, type EvalFeedback, type EvalRun, type Evaluation } from "../api";

type MetricKey = "ndcg@10" | "map";

function niceMax(value: number): number {
  return Math.max(0.1, Math.ceil(value * 10 + 0.0001) / 10);
}

function ticks(max: number): number[] {
  const step = max > 0.5 ? 0.2 : 0.1;
  const out = [];
  for (let v = 0; v <= max + 1e-9; v += step) out.push(Math.round(v * 10) / 10);
  return out;
}

/** Horizontal bars, one per run, in pipeline order.  One hue: the runs are compared by length. */
function BarPanel({ title, runs, metric, max }: { title: string; runs: EvalRun[]; metric: MetricKey; max: number }) {
  return (
    <div className="bar-panel">
      <h4>{title}</h4>
      <div className="bars">
        <div className="bar-grid" aria-hidden="true">
          {ticks(max).map((t) => <span key={t} style={{ left: `${(t / max) * 100}%` }} />)}
        </div>
        {runs.map((run) => {
          const value = run[metric];
          const tip = `${run.label}: nDCG@10 ${run["ndcg@10"].toFixed(4)}, MAP ${run.map.toFixed(4)}, ` +
            `Recall@100 ${run["recall@100"].toFixed(4)}, ${Math.round(run.ms.total ?? 0)} ms per query`;
          return (
            <div key={run.name} className="bar-row has-tip" data-tip={tip} tabIndex={0}>
              <span className="bar-label">{run.label}</span>
              <span className="bar-track">
                <span className="bar" style={{ width: `${(value / max) * 100}%` }} />
                <span className="bar-value">{value.toFixed(3)}</span>
              </span>
            </div>
          );
        })}
        <div className="bar-axis" aria-hidden="true">
          <span className="bar-label" />
          <span className="bar-track axis">
            {ticks(max).map((t) => <span key={t} style={{ left: `${(t / max) * 100}%` }}>{t.toFixed(1)}</span>)}
          </span>
        </div>
      </div>
    </div>
  );
}

/** Before -> after per system (dumbbell): one hue, the lighter dot is "before". */
function Dumbbell({ rows, metric, title }: { rows: EvalFeedback[]; metric: MetricKey; title: string }) {
  const max = niceMax(Math.max(...rows.flatMap((r) => [r.before[metric], r.after[metric]])) * 1.15);
  return (
    <div className="bar-panel">
      <h4>{title}</h4>
      <div className="bars">
        <div className="bar-grid" aria-hidden="true">
          {ticks(max).map((t) => <span key={t} style={{ left: `${(t / max) * 100}%` }} />)}
        </div>
        {rows.map((row) => {
          const a = row.before[metric], b = row.after[metric];
          const lo = Math.min(a, b), hi = Math.max(a, b);
          const up = b >= a;
          const tip = `${row.label}: ${a.toFixed(4)} → ${b.toFixed(4)} (${up ? "+" : "−"}${Math.abs(b - a).toFixed(4)}) over ${row.queries} queries`;
          return (
            <div key={row.name} className="bar-row has-tip" data-tip={tip} tabIndex={0}>
              <span className="bar-label">{row.label}</span>
              <span className="bar-track db">
                <span className="db-line" style={{ left: `${(lo / max) * 100}%`, width: `${((hi - lo) / max) * 100}%` }} />
                <span className="db-dot before" style={{ left: `${(a / max) * 100}%` }} />
                <span className="db-dot after" style={{ left: `${(b / max) * 100}%` }} />
                <span className={`db-val ${up ? "left" : "right"}`} style={{ left: `${(a / max) * 100}%` }}>{a.toFixed(3)}</span>
                <span className={`db-val ${up ? "right" : "left"} strong`} style={{ left: `${(b / max) * 100}%` }}>{b.toFixed(3)}</span>
              </span>
            </div>
          );
        })}
        <div className="bar-axis" aria-hidden="true">
          <span className="bar-label" />
          <span className="bar-track axis">
            {ticks(max).map((t) => <span key={t} style={{ left: `${(t / max) * 100}%` }}>{t.toFixed(1)}</span>)}
          </span>
        </div>
      </div>
    </div>
  );
}

function significance(p: number | null): string {
  if (p === null) return "";
  return p < 0.01 ? "**" : p < 0.05 ? "*" : "";
}

function DatasetSection({ data }: { data: EvalDataset }) {
  const max = niceMax(Math.max(...data.runs.map((r) => Math.max(r["ndcg@10"], r.map))) * 1.12);
  const main = data.feedback.filter((f) => !f.name.includes("CE order only"));
  return (
    <section className="card eval-card">
      <h2>{data.title}</h2>
      <p className="hint">{data.n_docs.toLocaleString()} documents · {data.n_queries} test queries with relevance judgments</p>

      <h3>Retrieval runs</h3>
      <div className="panel-pair">
        <BarPanel title="nDCG@10" runs={data.runs} metric="ndcg@10" max={max} />
        <BarPanel title="MAP@100" runs={data.runs} metric="map" max={max} />
      </div>
      <table className="eval-table">
        <thead>
          <tr><th>Run</th><th>nDCG@10</th><th>MAP@100</th><th>Recall@100</th><th>ms / query</th></tr>
        </thead>
        <tbody>
          {data.runs.map((run) => (
            <tr key={run.name}>
              <td>{run.label}</td>
              <td>{run["ndcg@10"].toFixed(4)}{significance(run.p_ndcg_vs_bm25)}</td>
              <td>{run.map.toFixed(4)}</td>
              <td>{run["recall@100"].toFixed(4)}</td>
              <td>{Math.round(run.ms.total ?? 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="footnote">* / ** nDCG@10 differs from BM25 with p &lt; 0.05 / p &lt; 0.01 (paired t-test over the queries).</p>

      {main.length > 0 && (
        <>
          <h3>Relevance feedback (Rocchio)</h3>
          <p className="hint">
            The top {main[0].judged} results of each system are marked with the true judgments, the query is
            modified and searched again. Scores are computed on the residual collection: the marked
            documents are removed from both rankings and from the judgments, so they measure how well
            each query finds relevant documents the user has not seen yet.
          </p>
          <div className="db-legend">
            <span><span className="db-dot before inline" /> before feedback</span>
            <span><span className="db-dot after inline" /> after one round of feedback</span>
          </div>
          <div className="panel-pair">
            <Dumbbell rows={main} metric="ndcg@10" title="nDCG@10 (residual)" />
            <Dumbbell rows={main} metric="map" title="MAP (residual)" />
          </div>
          <table className="eval-table">
            <thead>
              <tr><th>System</th><th>Queries</th><th>nDCG@10 before</th><th>after</th><th>MAP before</th><th>after</th><th>p (nDCG)</th></tr>
            </thead>
            <tbody>
              {data.feedback.map((row) => (
                <tr key={row.name}>
                  <td>{row.label}</td>
                  <td>{row.queries}</td>
                  <td>{row.before["ndcg@10"].toFixed(4)}</td>
                  <td>{row.after["ndcg@10"].toFixed(4)}</td>
                  <td>{row.before.map.toFixed(4)}</td>
                  <td>{row.after.map.toFixed(4)}</td>
                  <td>{row.p_ndcg === null ? "–" : row.p_ndcg < 0.001 ? "< 0.001" : row.p_ndcg.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="footnote">
            "Queries" is the number of queries that still have a relevant document left after the top {main[0].judged} are removed.
          </p>
        </>
      )}
    </section>
  );
}

export function EvaluationView() {
  const [data, setData] = useState<Evaluation | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.evaluation().then(setData).catch((e) => setError(String(e.message ?? e)));
  }, []);
  if (error) return <p className="error">{error}</p>;
  if (!data) return <p className="empty">Loading …</p>;
  if (!data.available || !data.datasets) {
    return (
      <section className="card">
        <h2>Evaluation</h2>
        <p className="empty">No results yet. Run <code>python -m scripts.evaluate</code> and reload this page.</p>
      </section>
    );
  }
  const s = data.settings ?? {};
  return (
    <div className="eval">
      <section className="card">
        <h2>Evaluation on BEIR</h2>
        <p className="hint">
          Generated {data.generated_at} with <code>python -m scripts.evaluate</code>, which calls the same
          pipeline as the search page. Dense model <code>{s.embed_model}</code>, cross-encoder <code>{s.rerank_model}</code>
          {s.llm && <>, LLM <code>{s.llm_model}</code></>} on {s.device}. BM25 k1 = {s.bm25_k1}, b = {s.bm25_b};
          RRF k = {s.rrf_k}; re-ranking depth {s.rerank_k}; Rocchio α = {s.alpha}, β = {s.beta}, γ = {s.gamma},
          at most {s.max_expansion_terms} added terms
          {s.feedback_rank_weight != null && <>; after feedback the re-ranked results are ordered by
            RRF(cross-encoder rank, {s.feedback_rank_weight} × Rocchio rank)</>}.
        </p>
      </section>
      {Object.entries(data.datasets).map(([name, dataset]) => <DatasetSection key={name} data={dataset} />)}
    </div>
  );
}
