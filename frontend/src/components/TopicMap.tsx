import Plotly from "plotly.js-basic-dist-min";
import { useEffect, useRef } from "react";
import type { ClusterResponse, Mark, Result, Topic } from "../api";
import { MAX_TOPICS, ShapeSwatch, type Theme, topicStyle } from "../theme";

interface Props {
  clusters: ClusterResponse;
  results: Result[];
  marks: Record<number, Mark>;
  selected: number | null;
  theme: Theme;
  onSelectDoc: (docId: number) => void;
  onSelectTopic: (topicId: number | null) => void;
}

const FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';

function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/** Plotly hover labels do not wrap: break a title into lines of about `width` characters. */
function wrap(text: string, width = 46, maxLines = 3): string {
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    if (line && line.length + word.length + 1 > width) {
      lines.push(line);
      line = word;
    } else {
      line = line ? `${line} ${word}` : word;
    }
  }
  if (line) lines.push(line);
  const shown = lines.slice(0, maxLines).map(escapeHtml);
  if (lines.length > maxLines) shown[maxLines - 1] += " …";
  return shown.join("<br>");
}

/** 2-D map of the result set: one marker per document, coloured and shaped by cluster. */
export function TopicMap({ clusters, results, marks, selected, theme, onSelectDoc, onSelectTopic }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const onSelectDocRef = useRef(onSelectDoc);
  onSelectDocRef.current = onSelectDoc;
  const bound = useRef(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const byId = new Map(results.map((r) => [r.doc_id, r]));
    const traces: any[] = [];

    for (const topic of clusters.topics) {
      const points = clusters.points.filter((p) => p.topic === topic.id);
      if (!points.length) continue;
      const style = topicStyle(theme, topic.id);
      const dimmed = selected !== null && selected !== topic.id;
      traces.push({
        type: "scatter", mode: "markers", name: topic.label,
        x: points.map((p) => p.x), y: points.map((p) => p.y),
        customdata: points.map((p) => [p.doc_id, byId.get(p.doc_id)?.rank ?? "", escapeHtml(topic.label)]),
        text: points.map((p) => wrap(byId.get(p.doc_id)?.title ?? String(p.doc_id))),
        hovertemplate: "<b>#%{customdata[1]}</b>  %{text}<br><i>%{customdata[2]}</i><extra></extra>",
        marker: {
          color: style.color, symbol: style.shape, size: topic.id < 0 ? 8 : 11,
          opacity: dimmed ? 0.16 : topic.id < 0 ? 0.75 : 1,
          line: { color: theme.surface, width: 1.5 },   // surface ring keeps overlapping markers apart
        },
      });
    }

    // documents the user marked relevant: a ring around the marker
    const relevant = clusters.points.filter((p) => marks[p.doc_id] === "relevant");
    if (relevant.length) {
      traces.push({
        type: "scatter", mode: "markers", hoverinfo: "skip",
        x: relevant.map((p) => p.x), y: relevant.map((p) => p.y),
        marker: { symbol: "circle-open", size: 21, color: theme.good, line: { color: theme.good, width: 2.5 } },
      });
    }

    // the query itself, and where Rocchio moved it
    const annotations: any[] = [];
    const q0 = clusters.query_points.find((p) => p.kind === "query");
    const q1 = clusters.query_points.find((p) => p.kind === "feedback");
    const queryPoints = [q0, q1].filter(Boolean) as { kind: string; x: number; y: number }[];
    if (queryPoints.length) {
      traces.push({
        type: "scatter", mode: "markers+text", hoverinfo: "skip",
        x: queryPoints.map((p) => p.x), y: queryPoints.map((p) => p.y),
        // one label only: the two stars are usually close together and two labels would collide.
        // After feedback the label goes on the side away from the original query.
        text: queryPoints.map((p) => (q1 ? (p.kind === "feedback" ? "query after feedback" : "") : "query")),
        textposition: q0 && q1 && q1.y < q0.y ? "bottom center" : "top center",
        textfont: { color: theme.text, size: 12, family: FONT },
        marker: {
          symbol: "star", size: 17, color: queryPoints.map((p) => (p.kind === "query" && q1 ? theme.textSecondary : theme.text)),
          line: { color: theme.surface, width: 1.5 },
        },
      });
    }
    if (q0 && q1) {
      annotations.push({
        x: q1.x, y: q1.y, ax: q0.x, ay: q0.y, xref: "x", yref: "y", axref: "x", ayref: "y",
        showarrow: true, arrowhead: 2, arrowsize: 1.1, arrowwidth: 1.5, arrowcolor: theme.text,
        standoff: 11, startstandoff: 11, text: "",
      });
    }

    const axis = { visible: false, zeroline: false, showgrid: false, fixedrange: true };
    const layout = {
      height: 330, margin: { l: 6, r: 6, t: 22, b: 6 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      showlegend: false, hovermode: "closest", hoverdistance: 26,
      xaxis: axis, yaxis: axis, annotations,
      hoverlabel: { bgcolor: theme.surface, bordercolor: theme.grid, align: "left",
                    font: { color: theme.text, size: 12, family: FONT } },
      font: { family: FONT, color: theme.text },
    };
    Plotly.react(el, traces, layout, { displayModeBar: false, responsive: true }).then((plot) => {
      if (!bound.current) {
        bound.current = true;
        plot.on("plotly_click", (event: any) => {
          const docId = event?.points?.[0]?.customdata?.[0];
          if (typeof docId === "number") onSelectDocRef.current(docId);
        });
      }
    });
  }, [clusters, results, marks, selected, theme]);

  useEffect(() => {
    const el = ref.current;
    return () => { if (el) Plotly.purge(el); };
  }, []);

  return (
    <div>
      <div ref={ref} className="topic-map" role="img"
           aria-label="Two-dimensional map of the result documents, grouped by topic. The same grouping is available as a list with the By topic view." />
      <TopicLegend topics={clusters.topics} selected={selected} theme={theme} onSelect={onSelectTopic}
                   hasFeedbackQuery={clusters.query_points.some((p) => p.kind === "feedback")} />
    </div>
  );
}

function TopicLegend({ topics, selected, theme, onSelect, hasFeedbackQuery }: {
  topics: Topic[]; selected: number | null; theme: Theme; onSelect: (id: number | null) => void;
  hasFeedbackQuery: boolean;
}) {
  return (
    <div className="legend">
      {topics.map((topic) => {
        const style = topicStyle(theme, topic.id);
        const active = selected === topic.id;
        return (
          <button key={topic.id} type="button" className={`legend-item${active ? " active" : ""}`}
                  aria-pressed={active} title={topic.words.length ? `Top terms: ${topic.words.join(", ")}` : undefined}
                  onClick={() => onSelect(active ? null : topic.id)}>
            <ShapeSwatch shape={style.shape} color={style.color} />
            <span className="legend-label">{topic.label}</span>
            <span className="legend-count">{topic.size}</span>
          </button>
        );
      })}
      <div className="legend-note">
        {hasFeedbackQuery && (
          <span className="legend-key"><ShapeSwatch shape="star" color={theme.textSecondary} /> original query</span>
        )}
        <span className="legend-key"><ShapeSwatch shape="star" color={theme.text} /> {hasFeedbackQuery ? "query after feedback" : "query"}</span>
        <span className="legend-key"><span className="ring" /> marked relevant</span>
        {topics.length > MAX_TOPICS + 1 && <span>only the {MAX_TOPICS} largest topics are coloured</span>}
      </div>
    </div>
  );
}
