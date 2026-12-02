"""
Offline evaluation comparing Phase 2 unrestricted hybrid retrieval vs.
Phase 3 metadata-aware multi-group retrieval (within the 3000-token budget).

Uses ``questions_practice.jsonl`` strictly for offline evaluation.
Reference answers and citations never enter the resolver or retriever.
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import AppConfig
from src.resolver import build_retrieval_plan, retrieve_with_plan
from src.retriever import HybridRetriever, RetrievalFilter, get_embedder
from src.schemas import QuestionRecord, RetrievedPassage


def _load_eval_items(path: Path) -> list[tuple[QuestionRecord, list[dict[str, Any]]]]:
    items: list[tuple[QuestionRecord, list[dict[str, Any]]]] = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            items.append((QuestionRecord.from_dict(raw), raw.get("sources", [])))
    return items


def _first_exact_rank(passages: list[RetrievedPassage], refs: list[dict[str, Any]]) -> int | None:
    targets = {(s["doc"], int(s["page"])) for s in refs}
    for rank, p in enumerate(passages, start=1):
        if (p.doc, p.page) in targets:
            return rank
    return None


def _first_doc_rank(passages: list[RetrievedPassage], refs: list[dict[str, Any]]) -> int | None:
    target_docs = {s["doc"] for s in refs}
    for rank, p in enumerate(passages, start=1):
        if p.doc in target_docs:
            return rank
    return None


def _coverage(passages: list[RetrievedPassage], refs: list[dict[str, Any]]) -> float:
    if not refs:
        return 1.0
    targets = {(s["doc"], int(s["page"])) for s in refs}
    found = {(p.doc, p.page) for p in passages}
    return len(targets & found) / len(targets)


def _count_tokens(passages: list[RetrievedPassage], retriever: HybridRetriever) -> int:
    tok = getattr(retriever.embedder, "tokenizer", None)
    total = 0
    for p in passages:
        if tok is not None and hasattr(tok, "encode"):
            total += len(tok.encode(p.text, add_special_tokens=False))
        else:
            total += len(p.text.split())
    return total


def _wrong_product_rate(
    passages: list[RetrievedPassage],
    resolved_doc_ids: set[str],
    retriever: HybridRetriever,
    product_status: str,
) -> float:
    """Fraction of policy passages in final evidence from non-target products."""
    if not passages or product_status != "identified" or not resolved_doc_ids:
        return 0.0
    id_to_meta = {m.doc_id: m for m in retriever.registry}
    allowed_prods = {
        (id_to_meta[d].insurer, id_to_meta[d].product_name)
        for d in resolved_doc_ids
        if d in id_to_meta
    }
    name_to_meta = {m.pdf_filename: m for m in retriever.registry}
    policy_passages = [p for p in passages if name_to_meta.get(p.doc) and name_to_meta[p.doc].doc_type == "policy"]
    if not policy_passages:
        return 0.0
    wrong = sum(
        1 for p in policy_passages
        if (name_to_meta[p.doc].insurer, name_to_meta[p.doc].product_name) not in allowed_prods
    )
    return wrong / len(policy_passages)


def _run_suite(
    label: str,
    fn: Any,
    items: list[tuple[QuestionRecord, list[dict[str, Any]]]],
    retriever: HybridRetriever,
) -> dict[str, Any]:
    answerable = [(q, r) for q, r in items if r]
    h1 = h3 = h5 = h10 = d10 = 0
    mrr_sum = cov_sum = wrong_prod_sum = 0.0
    latencies: list[float] = []
    tokens_list: list[int] = []
    per_q: list[dict[str, Any]] = []

    for q, refs in items:
        t0 = time.perf_counter()
        passages, plan = fn(q)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        tok_cnt = _count_tokens(passages, retriever)
        tokens_list.append(tok_cnt)

        er = _first_exact_rank(passages, refs) if refs else None
        dr = _first_doc_rank(passages, refs) if refs else None
        cov = _coverage(passages, refs) if refs else None

        allowed_ids = {
            e["doc_id"] for e in plan.resolved_editions
        } if plan else set()
        wpr = _wrong_product_rate(
            passages, allowed_ids, retriever, plan.product_status if plan else "unspecified"
        )

        if refs:
            if er is not None:
                if er <= 1:
                    h1 += 1
                if er <= 3:
                    h3 += 1
                if er <= 5:
                    h5 += 1
                if er <= 10:
                    h10 += 1
                mrr_sum += 1.0 / er
            if dr is not None and dr <= 10:
                d10 += 1
            cov_sum += cov or 0.0
            wrong_prod_sum += wpr

        per_q.append({
            "id": q.id,
            "question": q.question,
            "answerable": bool(refs),
            "expected": refs,
            "exact_rank": er,
            "doc_rank": dr,
            "coverage": cov,
            "tokens": tok_cnt,
            "latency_ms": dt_ms,
            "wrong_prod_rate": wpr,
            "plan": plan,
            "passages": [(p.doc, p.page, round(p.score, 4)) for p in passages],
        })

    n = max(1, len(answerable))
    return {
        "label": label,
        "hit@1": h1 / n,
        "hit@3": h3 / n,
        "hit@5": h5 / n,
        "hit@10": h10 / n,
        "mrr": mrr_sum / n,
        "doc@10": d10 / n,
        "cov": cov_sum / n,
        "wrong_prod_rate": wrong_prod_sum / n,
        "mean_tokens": statistics.mean(tokens_list),
        "mean_ms": statistics.mean(latencies),
        "per_q": per_q,
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    config = AppConfig(corpus_dir=Path("corpus"))
    embedder = get_embedder(config.embedding_model)
    retriever = HybridRetriever.from_corpus(config, embedder=embedder, use_cache=True)
    items = _load_eval_items(Path("questions_practice.jsonl"))

    # 1. Phase 2 unrestricted hybrid (final_top_k=8, 3000-token budget)
    res_p2 = _run_suite(
        "Phase 2 Unrestricted Hybrid",
        lambda q: (retriever.search(q, top_k=config.final_top_k, expand_context=False), None),
        items,
        retriever,
    )

    # 2. Phase 3 single-group metadata-aware (uses resolved_editions + reg_docs as single filter)
    def _p3_single_filter(q: QuestionRecord) -> tuple[list[RetrievedPassage], Any]:
        plan = build_retrieval_plan(q, retriever.registry, config)
        all_ids = {d for g in plan.retrieval_groups for d in g.allowed_doc_ids}
        if not all_ids:
            return [], plan
        hits = retriever.search(
            q,
            filt=RetrievalFilter(allowed_doc_ids=all_ids),
            top_k=config.final_top_k,
            expand_context=False,
        )
        return hits, plan

    res_p3_single = _run_suite(
        "Phase 3 Metadata-Filtered Single",
        _p3_single_filter,
        items,
        retriever,
    )

    # 3. Phase 3 multi-group retrieval orchestration
    def _p3_multi(q: QuestionRecord) -> tuple[list[RetrievedPassage], Any]:
        passages, plan, _ = retrieve_with_plan(q, retriever, config, expand_context=False)
        return passages, plan

    res_p3_multi = _run_suite(
        "Phase 3 Multi-Group Orchestrated",
        _p3_multi,
        items,
        retriever,
    )

    print("\n" + "=" * 84)
    print("PHASE 3 RESOLUTION & RETRIEVAL COMPARISON (3,000-TOKEN EVIDENCE BUDGET)")
    print("=" * 84)
    print(
        f"{'Method':<33} {'H@1':>5} {'H@3':>5} {'H@5':>5} {'H@10':>5} "
        f"{'MRR':>6} {'Doc@10':>6} {'Cov':>5} {'WrongP':>6} {'Toks':>6} {'ms/q':>6}"
    )
    for r in (res_p2, res_p3_single, res_p3_multi):
        print(
            f"{r['label']:<33} {r['hit@1']:>5.2f} {r['hit@3']:>5.2f} {r['hit@5']:>5.2f} "
            f"{r['hit@10']:>5.2f} {r['mrr']:>6.3f} {r['doc@10']:>6.2f} {r['cov']:>5.2f} "
            f"{r['wrong_prod_rate']:>6.2f} {r['mean_tokens']:>6.0f} {r['mean_ms']:>6.1f}"
        )

    print("\n" + "-" * 84)
    print("PER-QUESTION PHASE 3 MULTI-GROUP RESOLUTION & FINAL EVIDENCE")
    print("-" * 84)
    for pq in res_p3_multi["per_q"]:
        plan = pq["plan"]
        print(
            f"\n[{pq['id']}] exact_rank={pq['exact_rank']} cov={pq['coverage']} "
            f"tokens={pq['tokens']} latency={pq['latency_ms']:.1f}ms"
        )
        print(f"  Product: {plan.product_status} -> {plan.resolved_products}")
        print(f"  Edition: {plan.edition_status} -> {[e['pdf_filename'] for e in plan.resolved_editions]}")
        print(f"  Regulatory: {plan.regulatory_status} | Intents: {plan.intents}")
        print(f"  Groups: {[g.group_id for g in plan.retrieval_groups]}")
        if plan.uncertainties:
            print(f"  Uncertainties: {plan.uncertainties}")
        for idx, (doc, page, sc) in enumerate(pq["passages"], start=1):
            print(f"    #{idx}: {doc} p.{page} (score={sc:.4f})")


if __name__ == "__main__":
    main()
