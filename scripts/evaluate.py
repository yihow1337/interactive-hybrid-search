"""Evaluate every function of the system on the BEIR test collections.

    python -m scripts.evaluate                       # scifact + nfcorpus
    python -m scripts.evaluate --datasets nfcorpus --llm
    python -m scripts.evaluate --limit 50            # quick check on the first 50 queries

The script calls ``backend.pipeline.retrieve`` - the same function the Web API uses - so the
numbers describe the system that is demonstrated, not a separate re-implementation.

Part 1 - retrieval runs, full test collection, nDCG@10 / MAP@100 / Recall@100:

    bm25            BM25 on the homework index
    bm25+rm3        + pseudo relevance feedback (RM3: 10 documents, 10 terms, lambda 0.5)
    bm25+llm        + LLM expansion terms, all accepted (only with --llm)
    dense           BGE-M3 + FAISS
    hybrid          reciprocal rank fusion of bm25 and dense
    hybrid+rerank   + cross-encoder on the top 50

Part 2 - relevance feedback, residual collection method.  For every query the top 10 results
of a system are "shown to the user", who marks them with the true judgments (relevant /
non-relevant).  Rocchio modifies the query and the system searches again.  Because the
marked documents would trivially rank first, they are removed from both rankings and from
the judgments before the comparison, so the scores say how well each query finds relevant
documents *the user has not seen yet*.

Output: results/evaluation.json, results/evaluation.md, results/runs/*.trec
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

from backend import config
from backend.corpus import Collection, collection_dirs
from backend.expansion import LLMUnavailable, suggest_llm
from backend.metrics import evaluate_run, per_query_scores
from backend.models import get_encoder, get_reranker
from backend.pipeline import SearchParams, retrieve

RUNS = [
    ("bm25", "BM25 (homework index)", {"mode": "bm25", "rerank": False}, False),
    ("bm25+rm3", "BM25 + RM3 expansion", {"mode": "bm25", "rerank": False, "prf": True}, False),
    ("bm25+llm", "BM25 + LLM expansion", {"mode": "bm25", "rerank": False}, True),
    ("dense", "Dense (BGE-M3, FAISS)", {"mode": "dense", "rerank": False}, False),
    ("hybrid", "Hybrid (RRF)", {"mode": "hybrid", "rerank": False}, False),
    ("hybrid+rerank", "Hybrid + cross-encoder re-ranking", {"mode": "hybrid", "rerank": True}, False),
]
FEEDBACK_SYSTEMS = [
    ("bm25", "BM25", {"mode": "bm25", "rerank": False}),
    ("dense", "Dense", {"mode": "dense", "rerank": False}),
    ("hybrid", "Hybrid (RRF)", {"mode": "hybrid", "rerank": False}),
    ("hybrid+rerank", "Hybrid + re-ranking", {"mode": "hybrid", "rerank": True}),
]
METRICS = ("ndcg@10", "map", "recall@100")


def paired_p_value(a: list[float], b: list[float]) -> float | None:
    """Two-sided paired t-test (None when the two runs are identical)."""
    from scipy.stats import ttest_rel
    if len(a) < 2 or a == b:
        return None
    p = float(ttest_rel(a, b).pvalue)
    return None if p != p else p


def llm_expansion(col: Collection, query: str) -> list[dict]:
    text = col.engine.plain_text(query)
    base = dict(Counter(col.index.tokenizer.terms(text)))
    return [{"text": s["text"], "weight": s["weight"]} for s in suggest_llm(col.index, text, base)]


def run_system(col: Collection, qids: list[str], params: dict, use_llm: bool, label: str):
    """-> ({qid: [docno, ...]}, {qid: [(docno, rank)]}, mean milliseconds per stage)"""
    run: dict[str, list[str]] = {}
    stage_ms: Counter = Counter()
    if params["mode"] != "bm25":
        # time every run as a first-time query: no cached query vectors, models already loaded
        get_encoder()._cache.clear()
        get_encoder().encode(["warm up"])
    if params.get("rerank"):
        get_reranker().score("warm up", ["warm up"])
    started = time.time()
    for n, qid in enumerate(qids, 1):
        extra = {"expansion": llm_expansion(col, col.queries[qid])} if use_llm else {}
        r = retrieve(col, SearchParams(query=col.queries[qid], **params, **extra))
        run[qid] = [col.docnos[d] for d in r.doc_ids]
        stage_ms.update(r.timings)
        if n % 100 == 0 or n == len(qids):
            print(f"    {label:<34} {n:>4}/{len(qids)}  {time.time() - started:6.1f}s", flush=True)
    return run, {stage: round(ms / len(qids), 1) for stage, ms in stage_ms.items()}


def run_feedback(col: Collection, qids: list[str], params: dict, judged_k: int, label: str,
                 feedback_weight: float = config.FEEDBACK_RANK_WEIGHT) -> dict:
    """One round of true relevance feedback on the top ``judged_k`` results (residual method)."""
    before: dict[str, list[str]] = {}
    after: dict[str, list[str]] = {}
    residual_qrels: dict[str, dict[str, int]] = {}
    cut = config.RESULT_K - judged_k
    with_relevant = 0
    started = time.time()
    for n, qid in enumerate(qids, 1):
        query = col.queries[qid]
        judged = col.judgments(qid)
        first = retrieve(col, SearchParams(query=query, **params))
        shown = first.doc_ids[:judged_k]
        relevant = [d for d in shown if judged.get(d, 0) > 0]
        nonrelevant = [d for d in shown if judged.get(d, 0) <= 0]
        with_relevant += bool(relevant)
        second = retrieve(col, SearchParams(query=query, **params, relevant=relevant, nonrelevant=nonrelevant,
                                            hide_nonrelevant=False, feedback_weight=feedback_weight))
        seen = set(shown)
        before[qid] = [col.docnos[d] for d in first.doc_ids if d not in seen][:cut]
        after[qid] = [col.docnos[d] for d in second.doc_ids if d not in seen][:cut]
        residual_qrels[qid] = {col.docnos[d]: rel for d, rel in judged.items() if d not in seen}
        if n % 100 == 0 or n == len(qids):
            print(f"    feedback on {label:<22} {n:>4}/{len(qids)}  {time.time() - started:6.1f}s", flush=True)
    s_before, s_after = per_query_scores(before, residual_qrels), per_query_scores(after, residual_qrels)
    scored = sorted(s_before)
    return {
        "before": evaluate_run(before, residual_qrels), "after": evaluate_run(after, residual_qrels),
        "queries": len(scored), "queries_with_relevant_marked": with_relevant,
        "p_ndcg": paired_p_value([s_before[q]["ndcg@10"] for q in scored],
                                 [s_after[q]["ndcg@10"] for q in scored]),
    }


def write_trec(path, run: dict[str, list[str]], tag: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for qid, docnos in run.items():
            for rank, docno in enumerate(docnos, 1):
                f.write(f"{qid} Q0 {docno} {rank} {1.0 / rank:.6f} {tag}\n")


def evaluate_collection(col: Collection, args) -> dict:
    qids = sorted(col.queries)[: args.limit] if args.limit else sorted(col.queries)
    print(f"[{col.name}] {len(qids)} test queries, {col.n_docs} documents")
    runs_dir = config.RESULTS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    out_runs = []
    baseline: dict[str, dict[str, float]] = {}
    if args.only and "bm25" not in args.only:   # the significance test needs the BM25 scores
        bm25_run, _ = run_system(col, qids, RUNS[0][2], False, "BM25 (reference)")
        baseline = per_query_scores(bm25_run, col.qrels)
    for name, label, params, use_llm in RUNS:
        if args.only:
            if name not in args.only:
                continue
        elif use_llm and not args.llm:
            continue
        if params["mode"] != "bm25" and not col.has_dense:
            print(f"    {label}: skipped (no embeddings)")
            continue
        try:
            run, stage_ms = run_system(col, qids, params, use_llm, label)
        except LLMUnavailable as exc:
            print(f"    {label}: skipped ({exc})")
            continue
        write_trec(runs_dir / f"{col.name}.{name}.trec", run, name)
        scores = per_query_scores(run, col.qrels)
        if name == "bm25":
            baseline = scores
        row = {"name": name, "label": label, **evaluate_run(run, col.qrels), "ms": stage_ms}
        row["p_ndcg_vs_bm25"] = None if name == "bm25" else paired_p_value(
            [baseline[q]["ndcg@10"] for q in sorted(scores)], [scores[q]["ndcg@10"] for q in sorted(scores)])
        out_runs.append(row)

    feedback = []
    if not args.no_feedback:
        for name, label, params in FEEDBACK_SYSTEMS:
            if params["mode"] != "bm25" and not col.has_dense:
                continue
            row = {"name": name, "label": label, "judged": args.judged,
                   **run_feedback(col, qids, params, args.judged, label)}
            feedback.append(row)
            if params["rerank"]:
                # ablation: feedback changes the candidates only, the cross-encoder alone orders them
                feedback.append({"name": name + " (CE order only)", "label": label + ", CE order only",
                                 "judged": args.judged,
                                 **run_feedback(col, qids, params, args.judged, label + " [CE only]",
                                                feedback_weight=0.0)})
    return {"title": col.title, "n_docs": col.n_docs, "n_queries": len(qids), "runs": out_runs,
            "feedback": feedback}


def to_markdown(report: dict) -> str:
    s = report["settings"]
    lines = ["# Evaluation", "",
             f"Generated {report['generated_at']} by `python -m scripts.evaluate`.", "",
             f"Models: `{s['embed_model']}` (dense), `{s['rerank_model']}` (cross-encoder)"
             + (f", `{s['llm_model']}` (LLM expansion)" if s.get("llm") else "") + f"; device: {s['device']}.",
             f"BM25 k1={s['bm25_k1']}, b={s['bm25_b']}; RRF k={s['rrf_k']}; re-ranking depth {s['rerank_k']}; "
             f"Rocchio alpha={s['alpha']}, beta={s['beta']}, gamma={s['gamma']}, at most "
             f"{s['max_expansion_terms']} added terms; after feedback the re-ranked head is ordered by "
             f"RRF(cross-encoder rank, {s.get('feedback_rank_weight', config.FEEDBACK_RANK_WEIGHT):g} x Rocchio rank).", ""]
    for name, data in report["datasets"].items():
        lines += [f"## {data['title']} ({data['n_docs']} documents, {data['n_queries']} test queries)", "",
                  "| Run | nDCG@10 | MAP@100 | Recall@100 | ms / query |", "|---|---:|---:|---:|---:|"]
        for row in data["runs"]:
            p = row.get("p_ndcg_vs_bm25")
            star = "" if p is None else " \\*\\*" if p < 0.01 else " \\*" if p < 0.05 else ""
            lines.append(f"| {row['label']} | {row['ndcg@10']:.4f}{star} | {row['map']:.4f} | "
                         f"{row['recall@100']:.4f} | {row['ms'].get('total', 0):.0f} |")
        lines += ["", "\\* / \\*\\*: nDCG@10 differs from BM25 with p < 0.05 / p < 0.01 (paired t-test).", ""]
        if data["feedback"]:
            judged = data["feedback"][0]["judged"]
            lines += [f"Relevance feedback (Rocchio), top {judged} results judged, residual collection:", "",
                      "| System | Queries | nDCG@10 before | after | MAP before | after | p (nDCG) |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for row in data["feedback"]:
                p = row.get("p_ndcg")
                lines.append(f"| {row['label']} | {row['queries']} | {row['before']['ndcg@10']:.4f} | "
                             f"{row['after']['ndcg@10']:.4f} | {row['before']['map']:.4f} | "
                             f"{row['after']['map']:.4f} | {'-' if p is None else format(p, '.3g')} |")
            lines.append("")
    return "\n".join(lines)


def merge(old: dict, new: dict, keep_feedback: bool) -> dict:
    """``--only``: put the runs that were just computed into the existing report."""
    order = [name for name, *_ in RUNS]
    for name, data in new["datasets"].items():
        previous = old["datasets"].get(name)
        if previous is None:
            old["datasets"][name] = data
            continue
        runs = {row["name"]: row for row in previous["runs"]}
        runs.update({row["name"]: row for row in data["runs"]})
        previous["runs"] = sorted(runs.values(), key=lambda row: order.index(row["name"]))
        if not keep_feedback:
            previous["feedback"] = data["feedback"]
    old["generated_at"] = new["generated_at"]
    old["settings"]["llm"] = any(row["name"].endswith("+llm") for d in old["datasets"].values() for row in d["runs"])
    return old


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus"])
    parser.add_argument("--only", nargs="+", choices=[name for name, *_ in RUNS],
                        help="compute only these runs and merge them into the existing report")
    parser.add_argument("--limit", type=int, default=0, help="only the first N queries (quick check)")
    parser.add_argument("--judged", type=int, default=10, help="results judged in the feedback round")
    parser.add_argument("--llm", action="store_true", help="also evaluate LLM query expansion (needs Ollama)")
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--tag", default="", help="suffix of the output files (results/evaluation<tag>.json)")
    args = parser.parse_args()

    from backend.models import resolve_device
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "settings": {
            "embed_model": config.EMBED_MODEL, "rerank_model": config.RERANK_MODEL,
            "llm_model": config.LLM_MODEL, "llm": args.llm, "device": resolve_device(),
            "bm25_k1": config.BM25_K1, "bm25_b": config.BM25_B, "rrf_k": config.RRF_K,
            "sparse_k": config.SPARSE_K, "dense_k": config.DENSE_K, "rerank_k": config.RERANK_K,
            "alpha": config.ROCCHIO_ALPHA, "beta": config.ROCCHIO_BETA, "gamma": config.ROCCHIO_GAMMA,
            "max_expansion_terms": config.EXPANSION_MAX_TERMS,
            "feedback_rank_weight": config.FEEDBACK_RANK_WEIGHT,
            "rm3": {"fb_docs": config.RM3_FB_DOCS, "fb_terms": config.RM3_FB_TERMS,
                    "orig_weight": config.RM3_ORIG_WEIGHT},
            "limit": args.limit,
        },
        "datasets": {},
    }
    available = {d.name: d for d in collection_dirs()}
    for name in args.datasets:
        if name not in available:
            print(f"[{name}] not prepared - skipped")
            continue
        col = Collection(available[name])
        if not col.queries:
            print(f"[{name}] has no test queries - skipped")
            continue
        report["datasets"][name] = evaluate_collection(col, args)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = config.RESULTS_DIR / f"evaluation{args.tag}.json"
    if args.only and json_path.exists():
        report = merge(json.loads(json_path.read_text(encoding="utf-8")), report, keep_feedback=args.no_feedback)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = to_markdown(report)
    (config.RESULTS_DIR / f"evaluation{args.tag}.md").write_text(markdown, encoding="utf-8")
    print()
    print(markdown)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
