import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type ClusterResponse, type CollectionInfo, type Expansion, type LLMResponse, type Mark, type Mode,
         type Result, type SearchResponse, type Status, type Suggestion, type Topic } from "./api";
import { EvaluationView } from "./components/EvaluationView";
import { DocModal, ExpansionPanel, MetricTiles, PipelineStrip, QueryVector, RunHistory, type RunRecord } from "./components/Panels";
import { ResultCard } from "./components/ResultCard";
import { TopicMap } from "./components/TopicMap";
import { ShapeSwatch, topicStyle, useTheme } from "./theme";

type Marks = Record<number, Mark>;
interface Weights { alpha: number; beta: number; gamma: number }
interface RunArgs {
  collection: string; query: string; mode: Mode; rerank: boolean;
  expansion: Expansion[]; applied: Marks; weights: Weights;
}

const PAGE = 20;          // results shown before "show more"
const GROUP_PREVIEW = 4;  // results shown per topic in the grouped view

function idsOf(marks: Marks, kind: Mark): number[] {
  return Object.entries(marks).filter(([, m]) => m === kind).map(([id]) => Number(id));
}

function sameMarks(a: Marks, b: Marks): boolean {
  const ka = Object.keys(a), kb = Object.keys(b);
  return ka.length === kb.length && ka.every((k) => a[Number(k)] === b[Number(k)]);
}

function describeRun(a: RunArgs, res: SearchResponse): string {
  const parts = [res.mode === "hybrid" ? "Hybrid" : res.mode === "dense" ? "Dense" : "BM25"];
  if (res.reranked) parts.push("re-rank");
  if (a.expansion.length) parts.push(`${a.expansion.length} added term${a.expansion.length > 1 ? "s" : ""}`);
  const rel = idsOf(a.applied, "relevant").length, non = idsOf(a.applied, "nonrelevant").length;
  if (rel + non) parts.push(`feedback (${rel} relevant, ${non} not)`);
  return parts.join(" + ");
}

export default function App() {
  const theme = useTheme();
  const [tab, setTab] = useState<"search" | "evaluation">("search");
  const [collections, setCollections] = useState<CollectionInfo[]>([]);
  const [collection, setCollection] = useState("");
  const [status, setStatus] = useState<Status | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  // the query session
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<Mode>("hybrid");
  const [rerank, setRerank] = useState(true);
  const [query, setQuery] = useState("");
  const [expansion, setExpansion] = useState<Expansion[]>([]);
  const [marks, setMarks] = useState<Marks>({});       // what the user has ticked
  const [applied, setApplied] = useState<Marks>({});   // what the current result list was computed with
  const [weights, setWeights] = useState<Weights>({ alpha: 1, beta: 0.75, gamma: 0.15 });

  // server results
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [clusters, setClusters] = useState<ClusterResponse | null>(null);
  const [clusterState, setClusterState] = useState<"idle" | "loading" | "error">("idle");
  const [llm, setLlm] = useState<{ loading: boolean; data: LLMResponse | null }>({ loading: false, data: null });
  const [history, setHistory] = useState<RunRecord[]>([]);

  // presentation
  const [view, setView] = useState<"ranked" | "topics">("ranked");
  const [topic, setTopic] = useState<number | null>(null);
  const [shown, setShown] = useState(PAGE);
  const [expandedGroups, setExpandedGroups] = useState<Set<number>>(new Set());
  const [openDoc, setOpenDoc] = useState<number | null>(null);
  const [focusDoc, setFocusDoc] = useState<number | null>(null);
  const [showWeights, setShowWeights] = useState(false);

  const seq = useRef(0);
  const abort = useRef<AbortController | null>(null);
  const llmAbort = useRef<AbortController | null>(null);
  const runCounter = useRef(0);
  const defaultsLoaded = useRef(false);
  const collectionsRef = useRef<CollectionInfo[]>([]);
  collectionsRef.current = collections;

  // ------------------------------------------------------------------ start-up
  useEffect(() => {
    api.collections()
      .then((cols) => {
        setCollections(cols);
        if (cols.length) setCollection((c) => c || cols[0].name);
      })
      .catch((e) => setLoadError(String(e.message ?? e)));
  }, []);

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const poll = () => {
      api.status()
        .then((s) => {
          if (!alive) return;
          setStatus(s);
          if (!defaultsLoaded.current) {
            defaultsLoaded.current = true;
            setWeights({ alpha: s.settings.alpha, beta: s.settings.beta, gamma: s.settings.gamma });
          }
          if (!s.ready && !s.warm.error) timer = window.setTimeout(poll, 1500);
        })
        .catch(() => { if (alive) timer = window.setTimeout(poll, 3000); });
    };
    poll();
    return () => { alive = false; window.clearTimeout(timer); };
  }, []);

  // ------------------------------------------------------------------ searching
  const run = useCallback((a: RunArgs, fresh: boolean) => {
    if (!a.collection || !a.query.trim()) return;
    const id = ++seq.current;
    abort.current?.abort();
    const ctrl = new AbortController();
    abort.current = ctrl;
    setLoading(true);
    setError(null);
    const feedback = {
      relevant: idsOf(a.applied, "relevant"), nonrelevant: idsOf(a.applied, "nonrelevant"), ...a.weights,
    };
    api.search({ collection: a.collection, query: a.query, mode: a.mode, rerank: a.rerank,
                 expansion: a.expansion, ...feedback }, ctrl.signal)
      .then((res) => {
        if (id !== seq.current) return;
        setResponse(res);
        setLoading(false);
        setShown(PAGE);
        setTopic(null);
        setExpandedGroups(new Set());
        if (res.metrics) {
          const record: RunRecord = { id: ++runCounter.current, label: describeRun(a, res), metrics: res.metrics, ms: res.timings.total };
          setHistory((h) => [...(fresh ? [] : h), record].slice(-8));
        } else if (fresh) {
          setHistory([]);
        }
        const info = collectionsRef.current.find((c) => c.name === a.collection);
        if (info?.has_dense && res.results.length) {
          setClusterState("loading");
          api.cluster({ collection: a.collection, query: a.query, doc_ids: res.results.map((r) => r.doc_id), ...feedback }, ctrl.signal)
            .then((c) => {
              if (id !== seq.current) return;
              setClusters(c);
              setClusterState("idle");
            })
            .catch((e) => {
              if (id !== seq.current || e.name === "AbortError") return;
              setClusters(null);
              setClusterState("error");
            });
        } else {
          setClusters(null);
          setClusterState("idle");
        }
      })
      .catch((e) => {
        if (id !== seq.current || e.name === "AbortError") return;
        setError(String(e.message ?? e));
        setLoading(false);
      });
  }, []);

  const fetchLlm = useCallback((col: string, q: string) => {
    llmAbort.current?.abort();
    const ctrl = new AbortController();
    llmAbort.current = ctrl;
    setLlm({ loading: true, data: null });
    api.llm(col, q, ctrl.signal)
      .then((data) => setLlm({ loading: false, data }))
      .catch((e) => {
        if (e.name === "AbortError") return;
        setLlm({ loading: false, data: { available: false, model: "", suggestions: [], error: String(e.message ?? e) } });
      });
  }, []);

  const current: RunArgs = { collection, query, mode, rerank, expansion, applied, weights };

  const submit = (text: string) => {
    const q = text.trim();
    if (!q || !collection) return;
    setInput(q);
    setQuery(q);
    setExpansion([]);
    setMarks({});
    setApplied({});
    setClusters(null);
    run({ ...current, query: q, expansion: [], applied: {} }, true);
    fetchLlm(collection, q);
  };

  const changeMode = (next: Mode) => {
    setMode(next);
    if (query) run({ ...current, mode: next }, false);
  };

  const toggleRerank = () => {
    const next = !rerank;
    setRerank(next);
    if (query) run({ ...current, rerank: next }, false);
  };

  const toggleSuggestion = (s: Suggestion) => {
    const next = expansion.some((e) => e.text === s.text)
      ? expansion.filter((e) => e.text !== s.text)
      : [...expansion, { text: s.text, weight: s.weight, source: s.source }];
    setExpansion(next);
    run({ ...current, expansion: next }, false);
  };

  const toggleMark = (docId: number, m: Mark) => {
    setMarks((prev) => {
      const next = { ...prev };
      if (next[docId] === m) delete next[docId];
      else next[docId] = m;
      return next;
    });
  };

  const applyFeedback = () => {
    setApplied(marks);
    run({ ...current, applied: marks }, false);
  };

  const clearFeedback = () => {
    setMarks({});
    if (Object.keys(applied).length) {
      setApplied({});
      run({ ...current, applied: {} }, false);
    }
  };

  const changeCollection = (name: string) => {
    abort.current?.abort();
    llmAbort.current?.abort();
    seq.current++;
    setCollection(name);
    setQuery("");
    setInput("");
    setResponse(null);
    setClusters(null);
    setClusterState("idle");
    setExpansion([]);
    setMarks({});
    setApplied({});
    setHistory([]);
    setLlm({ loading: false, data: null });
    setError(null);
    setLoading(false);
  };

  // ------------------------------------------------------------------ derived
  const info = collections.find((c) => c.name === collection);
  const results = response?.results ?? [];
  const topicOf = useMemo(() => {
    const byId = new Map<number, Topic>((clusters?.topics ?? []).map((t) => [t.id, t]));
    const map = new Map<number, Topic>();
    for (const p of clusters?.points ?? []) {
      const t = byId.get(p.topic);
      if (t) map.set(p.doc_id, t);
    }
    return map;
  }, [clusters]);
  const filtered = topic === null ? results : results.filter((r) => topicOf.get(r.doc_id)?.id === topic);
  const selectedTopic = topic === null ? undefined : clusters?.topics.find((t) => t.id === topic);
  const nRelevant = idsOf(marks, "relevant").length;
  const nNonrelevant = idsOf(marks, "nonrelevant").length;
  const hasApplied = Object.keys(applied).length > 0;
  const weightsChanged = !!response && hasApplied && (response.feedback.alpha !== weights.alpha
    || response.feedback.beta !== weights.beta || response.feedback.gamma !== weights.gamma);
  const dirty = !sameMarks(marks, applied) || weightsChanged;
  const previousMetrics = history.length > 1 ? history[history.length - 2].metrics : undefined;

  const selectDocOnMap = (docId: number) => {
    const hit = results.find((r) => r.doc_id === docId);
    if (!hit) return;
    setTopic(null);
    setView("ranked");
    setShown((s) => Math.max(s, Math.ceil(hit.rank / PAGE) * PAGE));
    setFocusDoc(docId);
  };

  useEffect(() => {
    if (focusDoc === null) return;
    document.getElementById(`doc-${focusDoc}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
    const timer = window.setTimeout(() => setFocusDoc(null), 2400);
    return () => window.clearTimeout(timer);
  }, [focusDoc]);

  const card = (r: Result) => (
    <ResultCard key={r.doc_id} result={r} mark={marks[r.doc_id]} topic={topicOf.get(r.doc_id)} theme={theme}
                showJudgment={!!response?.metrics} focused={focusDoc === r.doc_id}
                onMark={toggleMark} onOpen={setOpenDoc}
                onSelectTopic={(id) => setTopic(id)} />
  );

  // ------------------------------------------------------------------ render
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" width="26" height="26"><rect width="32" height="32" rx="7" fill="var(--accent)" />
              <circle cx="14" cy="14" r="6.5" fill="none" stroke="#fff" strokeWidth="3" />
              <path d="M19 19l6 6" stroke="#fff" strokeWidth="3" strokeLinecap="round" /></svg>
          </span>
          <div>
            <div className="brand-title">Interactive Hybrid Search</div>
            <div className="brand-sub">sparse + dense retrieval · re-ranking · relevance feedback · result clustering</div>
          </div>
        </div>
        <nav className="tabs" aria-label="Pages">
          <button type="button" className={tab === "search" ? "on" : ""} onClick={() => setTab("search")}>Search</button>
          <button type="button" className={tab === "evaluation" ? "on" : ""} onClick={() => setTab("evaluation")}>Evaluation</button>
        </nav>
        <div className="topbar-right">
          <label className="collection-select">
            <span>Collection</span>
            <select value={collection} onChange={(e) => changeCollection(e.target.value)}>
              {collections.map((c) => <option key={c.name} value={c.name}>{c.title} ({c.n_docs.toLocaleString()} docs)</option>)}
            </select>
          </label>
          <StatusPill status={status} />
        </div>
      </header>

      {loadError && <p className="error banner">Cannot reach the back end: {loadError}</p>}
      {!loadError && collections.length === 0 && status && (
        <p className="error banner">No collection found. Run <code>python -m scripts.prepare_data</code> and restart the server.</p>
      )}

      {tab === "evaluation" ? <main className="page"><EvaluationView /></main> : (
        <main className="page">
          <section className="search-box">
            <form onSubmit={(e) => { e.preventDefault(); submit(input); }}>
              <input type="search" value={input} onChange={(e) => setInput(e.target.value)} autoFocus
                     placeholder={'Search the collection …   free text, "a phrase", term AND term, term OR term'}
                     aria-label="Query" />
              <button type="submit" className="primary" disabled={!input.trim() || !collection}>Search</button>
            </form>
            <div className="controls">
              <div className="segmented" role="group" aria-label="Retrieval mode">
                {(["bm25", "dense", "hybrid"] as Mode[]).map((m) => (
                  <button key={m} type="button" className={mode === m ? "on" : ""} aria-pressed={mode === m}
                          disabled={m !== "bm25" && info !== undefined && !info.has_dense}
                          title={m === "bm25" ? "Sparse ranking on the inverted index" : m === "dense" ? "BGE-M3 embeddings + FAISS" : "BM25 and dense, merged with reciprocal rank fusion"}
                          onClick={() => changeMode(m)}>
                    {m === "bm25" ? "BM25" : m === "dense" ? "Dense" : "Hybrid"}
                  </button>
                ))}
              </div>
              <label className="switch">
                <input type="checkbox" checked={rerank} onChange={toggleRerank} />
                <span className="switch-track" aria-hidden="true" />
                Neural re-ranking <span className="muted">(cross-encoder, top {status?.settings.rerank_k ?? 50})</span>
              </label>
            </div>
            {response?.did_you_mean && (
              <p className="did-you-mean">
                Did you mean <button type="button" className="link" onClick={() => submit(response.did_you_mean!)}>{response.did_you_mean}</button>?
              </p>
            )}
            {expansion.length > 0 && (
              <div className="accepted">
                <span className="muted">Added to the query:</span>
                {expansion.map((e) => (
                  <button key={e.text} type="button" className="chip on" title="Remove this term"
                          onClick={() => toggleSuggestion({ text: e.text, term: e.text, source: e.source as "rm3" | "llm", weight: e.weight, df: 0 })}>
                    {e.text} <span className="chip-weight">{e.source.toUpperCase()}</span> <span aria-hidden="true">✕</span>
                  </button>
                ))}
              </div>
            )}
            {info && info.samples.length > 0 && (
              <div className="samples">
                <span className="muted">{info.n_test_queries ? "Test queries:" : "Try:"}</span>
                {info.samples.map((s) => <button key={s} type="button" className="sample" onClick={() => submit(s)}>{s}</button>)}
              </div>
            )}
          </section>

          {error && <p className="error banner">{error}</p>}

          {!response && !loading && info && (
            <section className="card intro">
              <h2>{info.title}</h2>
              <p>{info.description}</p>
              <p className="hint">
                {info.n_docs.toLocaleString()} documents · {info.n_terms?.toLocaleString()} index terms · average length {info.avg_doc_len} terms
                {info.has_dense ? ` · embeddings: ${info.embed_model}` : " · no embeddings (BM25 only)"}
              </p>
              <ol>
                <li><b>Search.</b> BM25 on the inverted index and dense retrieval run side by side; their rankings are fused and the top results are re-scored by a cross-encoder.</li>
                <li><b>Give feedback.</b> Mark results as relevant or not relevant and search again — Rocchio moves both the term vector and the embedding of the query.</li>
                <li><b>Expand the query.</b> Accept or reject the terms proposed by pseudo relevance feedback (RM3) and by the LLM.</li>
                <li><b>Browse by topic.</b> The top 100 results are clustered and drawn on a 2-D topic map.</li>
              </ol>
            </section>
          )}

          {response && (
            <div className={`layout${loading ? " refreshing" : ""}`}>
              <div className="col-main">
                <PipelineStrip response={response} />
                {response.requested_mode !== response.mode && (
                  <p className="notice">This collection has no document embeddings yet, so the query ran with BM25 only.</p>
                )}
                {response.metrics && (
                  <MetricTiles metrics={response.metrics} previous={previousMetrics}
                               marked={response.feedback.relevant.length} />
                )}

                <section className="feedback-bar">
                  <div className="feedback-text">
                    <strong>Relevance feedback</strong>
                    {nRelevant + nNonrelevant === 0
                      ? <span className="muted"> — mark some results, then search again with the modified query.</span>
                      : <span> — <span className="count good">✓ {nRelevant} relevant</span> · <span className="count bad">✕ {nNonrelevant} not relevant</span>
                          {hasApplied && !dirty && <span className="muted"> (applied{idsOf(applied, "nonrelevant").length ? "; documents marked not relevant are hidden" : ""})</span>}</span>}
                  </div>
                  <div className="feedback-actions">
                    <button type="button" className="ghost" onClick={() => setShowWeights((v) => !v)} aria-expanded={showWeights}>
                      α {weights.alpha} · β {weights.beta} · γ {weights.gamma}
                    </button>
                    <button type="button" className="ghost" onClick={clearFeedback} disabled={nRelevant + nNonrelevant === 0 && !hasApplied}>Clear</button>
                    <button type="button" className="primary" onClick={applyFeedback} disabled={!dirty || loading}>
                      Search again with feedback
                    </button>
                  </div>
                  {showWeights && (
                    <div className="weights">
                      <span className="muted">Rocchio: q′ = α·q + β·mean(relevant) − γ·mean(not relevant)</span>
                      {(["alpha", "beta", "gamma"] as const).map((k) => (
                        <label key={k}>
                          {k === "alpha" ? "α original query" : k === "beta" ? "β relevant" : "γ not relevant"}
                          <input type="range" min={0} max={k === "gamma" ? 1 : 2} step={0.05} value={weights[k]}
                                 onChange={(e) => setWeights({ ...weights, [k]: Number(e.target.value) })} />
                          <output>{weights[k].toFixed(2)}</output>
                        </label>
                      ))}
                    </div>
                  )}
                </section>

                <div className="list-head">
                  <div className="segmented small" role="group" aria-label="Result view">
                    <button type="button" className={view === "ranked" ? "on" : ""} aria-pressed={view === "ranked"} onClick={() => setView("ranked")}>Ranked list</button>
                    <button type="button" className={view === "topics" ? "on" : ""} aria-pressed={view === "topics"}
                            disabled={!clusters} onClick={() => setView("topics")}>By topic</button>
                  </div>
                  {selectedTopic && (
                    <span className="filter-note">
                      <ShapeSwatch {...topicStyle(theme, selectedTopic.id)} /> {selectedTopic.label} · {filtered.length} results
                      <button type="button" className="link" onClick={() => setTopic(null)}>show all</button>
                    </span>
                  )}
                </div>

                {results.length === 0 && <p className="empty">No document matches this query.</p>}

                {view === "ranked" || !clusters ? (
                  <>
                    {(topic === null ? filtered.slice(0, shown) : filtered).map(card)}
                    {topic === null && shown < filtered.length && (
                      <button type="button" className="more" onClick={() => setShown((s) => s + PAGE)}>
                        Show {Math.min(PAGE, filtered.length - shown)} more of {filtered.length}
                      </button>
                    )}
                  </>
                ) : (
                  clusters.topics.filter((t) => topic === null || t.id === topic).map((t) => {
                    const group = results.filter((r) => topicOf.get(r.doc_id)?.id === t.id);
                    if (!group.length) return null;
                    const open = expandedGroups.has(t.id) || topic === t.id;
                    return (
                      <section key={t.id} className="group">
                        <header className="group-head">
                          <ShapeSwatch {...topicStyle(theme, t.id)} size={14} />
                          <h3>{t.label}</h3>
                          <span className="muted">{group.length} results · best rank {group[0].rank}</span>
                          {t.words.length > 0 && <span className="group-words">{t.words.slice(0, 6).join(" · ")}</span>}
                        </header>
                        {(open ? group : group.slice(0, GROUP_PREVIEW)).map(card)}
                        {group.length > GROUP_PREVIEW && topic !== t.id && (
                          <button type="button" className="more" onClick={() => setExpandedGroups((prev) => {
                            const next = new Set(prev);
                            if (next.has(t.id)) next.delete(t.id); else next.add(t.id);
                            return next;
                          })}>
                            {open ? "Show fewer" : `Show all ${group.length} in this topic`}
                          </button>
                        )}
                      </section>
                    );
                  })
                )}
              </div>

              <aside className="col-side">
                <ExpansionPanel rm3={response.suggestions} llm={llm} accepted={expansion}
                                maxTerms={status?.settings.max_expansion_terms ?? 10} onToggle={toggleSuggestion} />
                <section className="card">
                  <h3>Topic map</h3>
                  <p className="hint">
                    {results.length ? `The top ${results.length} results` : "The results"}, clustered with UMAP + HDBSCAN and labelled by c-TF-IDF.
                    Click a point to jump to the document, a topic to filter the list.
                  </p>
                  {!info?.has_dense ? <p className="empty">Clustering needs the document embeddings.</p>
                    : clusterState === "error" ? <p className="empty">Clustering failed for this result list.</p>
                    : !clusters ? <p className="empty">{status && !status.warm.clustering ? "Preparing the clustering models (first run only) …" : "Clustering …"}</p>
                    : (
                      <div className={clusterState === "loading" ? "stale" : ""}>
                        <TopicMap clusters={clusters} results={results} marks={marks} selected={topic} theme={theme}
                                  onSelectDoc={selectDocOnMap} onSelectTopic={setTopic} />
                      </div>
                    )}
                </section>
                <QueryVector terms={response.query_terms} mode={response.mode} />
                <RunHistory runs={history} />
              </aside>
            </div>
          )}
          {!response && loading && <p className="empty">Searching …</p>}
        </main>
      )}

      {openDoc !== null && collection && <DocModal collection={collection} docId={openDoc} onClose={() => setOpenDoc(null)} />}
    </div>
  );
}

function StatusPill({ status }: { status: Status | null }) {
  if (!status) return <span className="pill wait">connecting …</span>;
  if (status.warm.error) return <span className="pill bad" title={status.warm.error}>✕ model error</span>;
  if (!status.ready) {
    const step = !status.warm.encoder ? "encoder" : !status.warm.reranker ? "re-ranker" : "clustering";
    return <span className="pill wait">loading {step} …</span>;
  }
  return (
    <span className="pill ok" title={`${status.models.encoder} · ${status.models.reranker} · LLM ${status.llm.model}${status.llm.available ? "" : " (not available)"}`}>
      ✓ models ready · {status.device === "cuda" ? "GPU" : "CPU"}{status.llm.available ? " · LLM on" : " · LLM off"}
    </span>
  );
}
