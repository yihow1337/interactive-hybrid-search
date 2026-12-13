import type { Mark, Result, Topic } from "../api";
import { ShapeSwatch, type Theme, topicStyle } from "../theme";

interface Props {
  result: Result;
  mark: Mark | undefined;
  topic: Topic | undefined;
  theme: Theme;
  showJudgment: boolean;
  focused: boolean;
  onMark: (docId: number, mark: Mark) => void;
  onOpen: (docId: number) => void;
  onSelectTopic: (topicId: number) => void;
}

function Evidence({ result }: { result: Result }) {
  const items: { label: string; value: string; title: string }[] = [];
  if (result.bm25_rank !== undefined) {
    items.push({ label: "BM25", value: `#${result.bm25_rank}`, title: `BM25 score ${result.bm25}` });
  }
  if (result.dense_rank !== undefined) {
    items.push({ label: "Dense", value: `#${result.dense_rank}`, title: `cosine similarity ${result.dense}` });
  }
  if (result.rrf !== undefined) {
    items.push({ label: "RRF", value: result.rrf.toFixed(4), title: "reciprocal rank fusion score" });
  }
  if (result.ce !== undefined) {
    items.push({ label: "Cross-encoder", value: result.ce.toFixed(3), title: "relevance probability from the re-ranker" });
  }
  const moved = result.ce !== undefined && result.first_rank !== undefined ? result.first_rank - result.rank : 0;
  return (
    <div className="evidence">
      {items.map((item) => (
        <span key={item.label} className="evidence-item" title={item.title}>
          <span className="evidence-label">{item.label}</span> {item.value}
        </span>
      ))}
      {moved !== 0 && (
        <span className={`evidence-item moved ${moved > 0 ? "up" : "down"}`}
              title={`rank ${result.first_rank} before re-ranking`}>
          {moved > 0 ? "▲" : "▼"} {Math.abs(moved)} by re-ranking
        </span>
      )}
    </div>
  );
}

export function ResultCard({ result, mark, topic, theme, showJudgment, focused, onMark, onOpen, onSelectTopic }: Props) {
  const style = topic ? topicStyle(theme, topic.id) : null;
  return (
    <article id={`doc-${result.doc_id}`}
             className={`result${mark ? ` marked-${mark}` : ""}${focused ? " focused" : ""}`}>
      <div className="result-rank">{result.rank}</div>
      <div className="result-body">
        <div className="result-head">
          <button type="button" className="result-title" onClick={() => onOpen(result.doc_id)}>
            {result.title}
          </button>
          <div className="mark-buttons">
            <button type="button" className={`mark-btn relevant${mark === "relevant" ? " on" : ""}`}
                    aria-pressed={mark === "relevant"} title="Mark as relevant"
                    onClick={() => onMark(result.doc_id, "relevant")}>
              <span aria-hidden="true">✓</span> Relevant
            </button>
            <button type="button" className={`mark-btn nonrelevant${mark === "nonrelevant" ? " on" : ""}`}
                    aria-pressed={mark === "nonrelevant"} title="Mark as not relevant"
                    onClick={() => onMark(result.doc_id, "nonrelevant")}>
              <span aria-hidden="true">✕</span> Not relevant
            </button>
          </div>
        </div>
        <div className="result-meta">
          <span className="docno">{result.docno}</span>
          {topic && style && (
            <button type="button" className="topic-tag" onClick={() => onSelectTopic(topic.id)}
                    title="Show only this topic">
              <ShapeSwatch shape={style.shape} color={style.color} size={10} /> {topic.label}
            </button>
          )}
          {showJudgment && result.rel !== undefined && (
            <span className={`judgment${result.rel > 0 ? " positive" : ""}`}
                  title="Relevance judgment of the test collection for this query">
              {result.rel > 0 ? `● judged relevant (grade ${result.rel})` : "○ not judged relevant"}
            </span>
          )}
        </div>
        <p className="snippet">
          {result.snippet.map((seg, i) => (seg.h ? <mark key={i}>{seg.t}</mark> : <span key={i}>{seg.t}</span>))}
        </p>
        <Evidence result={result} />
      </div>
    </article>
  );
}
