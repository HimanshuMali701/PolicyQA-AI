"""
Offline retrieval evaluation script for PolicyQA-AI (Phase 2).

Uses ``questions_practice.jsonl`` strictly for offline evaluation.
Reference answers and citations NEVER enter the retrieval pipeline:
questions are passed through ``QuestionRecord.from_dict`` which strips
``answer`` and ``sources`` before retrieval.

Evaluates Dense-only, BM25-only, and Hybrid (RRF) retrieval, plus
cold build vs. warm cache performance and per-question diagnostics.
"""

from __future__ import annotations

import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import AppConfig
from src.retriever import HybridRetriever, get_embedder
from src.schemas import QuestionRecord, RetrievedPassage


def _load_eval_items(path: Path) -> list[tuple[QuestionRecord, list[dict[str, Any]]]]:
    """Return ``(sanitized_question, reference_sources)`` pairs."""
    items: list[tuple[QuestionRecord, list[dict[str, Any]]]] = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            q_rec = QuestionRecord.from_dict(raw)
            ref_sources = raw.get("sources", [])
            items.append((q_rec, ref_sources))
    return items


def _first_exact_rank(
    passages: list[RetrievedPassage],
    ref_sources: list[dict[str, Any]],
) -> int | None:
    """1-based rank of the first passage matching any ``(doc, page)``."""
    targets = {(s["doc"], int(s["page"])) for s in ref_sources}
    for rank, p in enumerate(passages, start=1):
        if (p.doc, p.page) in targets:
            return rank
    return None


def _first_doc_rank(
    passages: list[RetrievedPassage],
    ref_sources: list[dict[str, Any]],
) -> int | None:
    """1-based rank of the first passage matching any expected ``doc``."""
    target_docs = {s["doc"] for s in ref_sources}
    for rank, p in enumerate(passages, start=1):
        if p.doc in target_docs:
            return rank
    return None


def _source_coverage(
    passages: list[RetrievedPassage],
    ref_sources: list[dict[str, Any]],
    k: int = 10,
) -> float:
    """Fraction of distinct ``(doc, page)`` reference sources found in top-k."""
    if not ref_sources:
        return 1.0
    targets = {(s["doc"], int(s["page"])) for s in ref_sources}
    found = {(p.doc, p.page) for p in passages[:k]}
    return len(targets & found) / len(targets)


def _evaluate_method(
    name: str,
    search_fn: Any,
    items: list[tuple[QuestionRecord, list[dict[str, Any]]]],
    top_k: int = 10,
) -> dict[str, Any]:
    """Run one retrieval method over all items and compute metrics."""
    answerable = [(q, refs) for q, refs in items if refs]
    unanswerable = [(q, refs) for q, refs in items if not refs]

    hit1 = hit3 = hit5 = hit10 = 0
    doc_hit1 = doc_hit10 = 0
    mrr_sum = 0.0
    coverage_sum = 0.0
    latencies_ms: list[float] = []
    per_question: list[dict[str, Any]] = []

    for q, refs in items:
        t0 = time.perf_counter()
        passages = search_fn(q, top_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        exact_rank = _first_exact_rank(passages, refs) if refs else None
        doc_rank = _first_doc_rank(passages, refs) if refs else None
        cov = _source_coverage(passages, refs, k=top_k) if refs else None

        if refs:
            if exact_rank is not None:
                if exact_rank <= 1:
                    hit1 += 1
                if exact_rank <= 3:
                    hit3 += 1
                if exact_rank <= 5:
                    hit5 += 1
                if exact_rank <= 10:
                    hit10 += 1
                mrr_sum += 1.0 / exact_rank
            if doc_rank is not None:
                if doc_rank <= 1:
                    doc_hit1 += 1
                if doc_rank <= 10:
                    doc_hit10 += 1
            coverage_sum += cov or 0.0

        per_question.append(
            {
                "id": q.id,
                "question": q.question,
                "answerable": bool(refs),
                "expected": refs,
                "exact_rank": exact_rank,
                "doc_rank": doc_rank,
                "coverage": cov,
                "latency_ms": dt_ms,
                "top_results": [
                    {
                        "rank": i + 1,
                        "doc": p.doc,
                        "page": p.page,
                        "score": round(p.score, 4),
                        "expanded": p.expanded,
                    }
                    for i, p in enumerate(passages[:top_k])
                ],
            }
        )

    n = max(1, len(answerable))
    return {
        "method": name,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "hit@1": hit1 / n,
        "hit@3": hit3 / n,
        "hit@5": hit5 / n,
        "hit@10": hit10 / n,
        "mrr": mrr_sum / n,
        "doc_acc@1": doc_hit1 / n,
        "doc_acc@10": doc_hit10 / n,
        "mean_source_coverage": coverage_sum / n,
        "mean_latency_ms": statistics.mean(latencies_ms) if latencies_ms else 0.0,
        "per_question": per_question,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    corpus_dir = Path("corpus")
    questions_path = Path("questions_practice.jsonl")
    if not corpus_dir.is_dir() or not questions_path.is_file():
        print("Error: corpus/ and questions_practice.jsonl must exist.", file=sys.stderr)
        sys.exit(1)

    config = AppConfig(corpus_dir=corpus_dir)

    # 1. Measure model loading once
    t_model = time.perf_counter()
    embedder = get_embedder(config.embedding_model)
    model_load_s = time.perf_counter() - t_model

    # 2. Cold index build (clear cache first to measure true cold build)
    if config.cache_dir.exists():
        shutil.rmtree(config.cache_dir)

    cold_retriever = HybridRetriever.from_corpus(
        config, embedder=embedder, use_cache=True, extract_tables=True
    )
    cold_metrics = cold_retriever.metrics

    # 3. Warm cache load
    warm_retriever = HybridRetriever.from_corpus(
        config, embedder=embedder, use_cache=True, extract_tables=True
    )
    warm_metrics = warm_retriever.metrics

    # 4. Evaluate Dense, Sparse (BM25), and Hybrid (RRF)
    items = _load_eval_items(questions_path)

    dense_res = _evaluate_method(
        "Dense (bge-small-en-v1.5)",
        lambda q, k: warm_retriever.search_dense(q, top_k=k),
        items,
        top_k=10,
    )
    sparse_res = _evaluate_method(
        "Sparse (BM25Okapi)",
        lambda q, k: warm_retriever.search_sparse(q, top_k=k),
        items,
        top_k=10,
    )
    hybrid_res = _evaluate_method(
        "Hybrid (RRF k=60, no expansion)",
        lambda q, k: warm_retriever.search(q, top_k=k, expand_context=False),
        items,
        top_k=10,
    )
    hybrid_exp_res = _evaluate_method(
        "Hybrid (RRF k=60, with expansion)",
        lambda q, k: warm_retriever.search(q, top_k=k, expand_context=True),
        items,
        top_k=10,
    )

    # ── Print Report ─────────────────────────────────────────────────
    print("\n" + "=" * 76)
    print("PHASE 2 RETRIEVAL EVALUATION & PERFORMANCE REPORT")
    print("=" * 76)

    ws = cold_metrics.window_stats
    all_win_toks = [w.token_count for w in warm_retriever.windows]
    print(f"Embedding model          : {config.embedding_model} (CPU, float32)")
    print(f"Model load time          : {model_load_s:.2f}s")
    print(f"Cold index build time    : {cold_metrics.index_build_seconds:.2f}s")
    print(f"Warm cache load time     : {warm_metrics.cache_load_seconds:.4f}s")
    print(f"Embedding matrix shape   : {warm_metrics.embedding_shape}")
    print(f"Cache storage size       : {warm_metrics.cache_size_bytes / (1024 * 1024):.2f} MB")
    print(f"Original Phase 1 chunks  : {ws.original_chunks}")
    print(f"Oversized chunks split   : {ws.oversized_chunks}")
    print(f"Text retrieval windows   : {ws.total_windows}")
    print(f"Structured table windows : {cold_metrics.table_windows_count}")
    print(f"Total indexed windows    : {len(warm_retriever.windows)}")
    print(
        f"Window tokens (min/med/mean/max): "
        f"{min(all_win_toks)} / {sorted(all_win_toks)[len(all_win_toks)//2]} / "
        f"{sum(all_win_toks)/len(all_win_toks):.1f} / {max(all_win_toks)}"
    )

    print("\n" + "-" * 76)
    print("OFFLINE METRICS (5 Answerable Practice Questions; p06 Unanswerable Excluded)")
    print("-" * 76)
    header = (
        f"{'Method':<34} {'H@1':>6} {'H@3':>6} {'H@5':>6} "
        f"{'H@10':>6} {'MRR':>6} {'Doc@10':>7} {'Cov':>6} {'ms/q':>7}"
    )
    print(header)
    for res in (dense_res, sparse_res, hybrid_res, hybrid_exp_res):
        print(
            f"{res['method']:<34} "
            f"{res['hit@1']:>6.2f} {res['hit@3']:>6.2f} {res['hit@5']:>6.2f} "
            f"{res['hit@10']:>6.2f} {res['mrr']:>6.3f} {res['doc_acc@10']:>7.2f} "
            f"{res['mean_source_coverage']:>6.2f} {res['mean_latency_ms']:>7.1f}"
        )

    print("\n" + "-" * 76)
    print("PER-QUESTION HYBRID (RRF, NO EXPANSION) RETRIEVED SOURCES")
    print("-" * 76)
    for pq in hybrid_res["per_question"]:
        status = "ANSWERABLE" if pq["answerable"] else "UNANSWERABLE"
        print(
            f"\n[{pq['id']}] ({status}) exact_rank={pq['exact_rank']} "
            f"doc_rank={pq['doc_rank']} cov={pq['coverage']} "
            f"latency={pq['latency_ms']:.1f}ms"
        )
        print(f"  Q: {pq['question']}")
        if pq["expected"]:
            exp_str = ", ".join(f"{e['doc']} p.{e['page']}" for e in pq["expected"])
            print(f"  Expected: {exp_str}")
        for r in pq["top_results"][:5]:
            print(
                f"    #{r['rank']}: {r['doc']} p.{r['page']} (score={r['score']:.4f})"
            )


if __name__ == "__main__":
    main()
