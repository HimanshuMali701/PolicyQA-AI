"""
End-to-end sequential QA pipeline orchestrator for PolicyQA-AI (Phase 4).

Flow per question:
1. Resolve product, edition, and regulatory context (Phase 3).
2. Retrieve and assemble evidence (Phase 2/3).
3. Deterministic abstention if named product is absent from corpus and no
   regulatory group applies.
4. Build grounded prompt and call local Ollama LLM (at most 1 initial call
   + 1 corrective repair call if validation fails).
5. Map validated evidence IDs to deduplicated citations.
6. Write ``answers.jsonl`` and ``trace.jsonl`` incrementally.
7. Isolate per-question failures so batch execution always continues.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import AppConfig
from .ingestion import load_questions
from .llm import LLMError, OllamaClient
from .prompts import (
    EvidenceItem,
    build_evidence_items,
    build_qa_prompt,
    build_repair_prompt,
    build_response_schema,
    build_stage1_prompt,
    build_stage1_schema,
    build_stage2_prompt,
    should_use_two_stage,
)
from .resolver import retrieve_with_plan
from .retriever import HybridRetriever, get_embedder
from .schemas import AnswerRecord, QuestionRecord, TraceRecord
from .validator import (
    ValidationResult,
    validate_llm_response,
    validate_stage1_extraction,
)

logger = logging.getLogger(__name__)


@dataclass
class PipelineSummary:
    """Aggregate statistics returned by ``run_pipeline``."""

    total_questions: int = 0
    succeeded: int = 0
    abstained: int = 0
    failed: int = 0
    total_model_calls: int = 0
    total_seconds: float = 0.0


def process_single_question(
    question: QuestionRecord,
    retriever: HybridRetriever,
    llm_client: OllamaClient,
    config: AppConfig,
) -> tuple[AnswerRecord, TraceRecord, int]:
    """
    Process one ``QuestionRecord`` end-to-end and return
    ``(answer_record, trace_record, model_calls)``.
    """
    t_total = time.perf_counter()
    model_calls = 0

    # 1. Resolve & retrieve
    passages, plan, trace = retrieve_with_plan(
        question, retriever, config, expand_context=False
    )
    trace.model_name = llm_client.model

    # 2. Deterministic abstention when named product is absent from corpus
    if plan.product_status == "absent_from_corpus" and not passages:
        elapsed_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
        reason = "; ".join(plan.uncertainties) or "The named product is not in the supplied corpus."
        ans = AnswerRecord(
            id=question.id,
            answer=f"The supplied corpus does not cover this product. ({reason})",
            citations=[],
            status="insufficient_evidence",
            timing_ms=elapsed_ms,
        )
        trace.model_calls = 0
        trace.timing_ms = elapsed_ms
        return ans, trace, 0

    # 3. Assign deterministic E1..En evidence IDs
    evidence_items: list[EvidenceItem] = build_evidence_items(
        passages, plan, retriever.registry, pdf_dir=config.pdf_dir
    )
    by_id = {e.evidence_id: e for e in evidence_items}

    # 4. Single-stage default; adaptive two-stage only when explicitly enabled
    if config.enable_two_stage and should_use_two_stage(question, plan, evidence_items):
        s1_sys, s1_user = build_stage1_prompt(question, plan, evidence_items)
        s1_schema = build_stage1_schema([e.evidence_id for e in evidence_items])
        s1_resp = llm_client.chat(
            system_prompt=s1_sys,
            user_prompt=s1_user,
            response_schema=s1_schema,
        )
        model_calls += getattr(s1_resp, "http_attempts", 1)
        logger.info(
            "[%s] Stage 1 extraction: prompt_toks=%s eval_toks=%s latency=%.0fms",
            question.id,
            s1_resp.prompt_eval_count,
            s1_resp.eval_count,
            s1_resp.latency_ms,
        )
        s1_val = validate_stage1_extraction(
            s1_resp.content, evidence_items, question.question
        )
        if s1_val.warnings:
            logger.info("[%s] Stage 1 warnings: %s", question.id, "; ".join(s1_val.warnings))

        # Clean Stage 1 abstention when evidence is insufficient and no validated facts exist
        if s1_val.is_valid and not s1_val.sufficient_evidence and not s1_val.validated_facts:
            elapsed_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
            trace.model_calls = model_calls
            trace.timing_ms = elapsed_ms
            msg = s1_val.missing_information or "The supplied evidence does not establish the requested information."
            ans = AnswerRecord(
                id=question.id,
                answer=msg,
                citations=[],
                status="insufficient_evidence",
                timing_ms=elapsed_ms,
            )
            return ans, trace, model_calls

        if s1_val.is_valid and s1_val.validated_facts:
            sys_prompt, user_prompt = build_stage2_prompt(
                question, plan, s1_val.validated_facts, by_id, s1_val.missing_information
            )
            valid_stage2_eids = list(dict.fromkeys(f["evidence_id"] for f in s1_val.validated_facts))
            q_schema = build_response_schema(valid_stage2_eids)
        else:
            sys_prompt, user_prompt = build_qa_prompt(question, plan, evidence_items)
            q_schema = build_response_schema([e.evidence_id for e in evidence_items])
    else:
        sys_prompt, user_prompt = build_qa_prompt(question, plan, evidence_items)
        q_schema = build_response_schema([e.evidence_id for e in evidence_items])

    # 5. Initial LLM call
    resp = llm_client.chat(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        response_schema=q_schema,
    )
    model_calls += getattr(resp, "http_attempts", 1)
    logger.info(
        "[%s] LLM call #1: prompt_toks=%s eval_toks=%s latency=%.0fms",
        question.id,
        resp.prompt_eval_count,
        resp.eval_count,
        resp.latency_ms,
    )

    val: ValidationResult = validate_llm_response(
        resp.content, evidence_items, question.question, plan=plan
    )

    # 6. At most ONE corrective repair call if invalid
    if not val.is_valid:
        logger.warning(
            "[%s] Initial LLM output failed validation (%s); attempting single repair.",
            question.id,
            "; ".join(val.errors),
        )
        repair_user_prompt = build_repair_prompt(
            user_prompt, resp.content, val.errors
        )
        repair_resp = llm_client.chat(
            system_prompt=sys_prompt,
            user_prompt=repair_user_prompt,
            response_schema=q_schema,
        )
        model_calls += getattr(repair_resp, "http_attempts", 1)
        logger.info(
            "[%s] LLM repair call: prompt_toks=%s eval_toks=%s latency=%.0fms",
            question.id,
            repair_resp.prompt_eval_count,
            repair_resp.eval_count,
            repair_resp.latency_ms,
        )
        val = validate_llm_response(
            repair_resp.content, evidence_items, question.question, plan=plan
        )

    elapsed_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    trace.model_calls = model_calls
    trace.timing_ms = elapsed_ms

    if not val.is_valid:
        err_msg = f"Validation failed after repair: {'; '.join(val.errors)}"
        logger.error("[%s] %s", question.id, err_msg)
        trace.error = err_msg
        # If the only error was status='answered' with an abstention message, preserve the abstention text
        only_status_abstention = (
            len(val.errors) == 1
            and "contradicts status='answered'" in val.errors[0]
            and bool(val.answer.strip())
        )
        ans_text = (
            val.answer.strip()
            if only_status_abstention
            else "Unable to generate a validated grounded answer from the supplied documents."
        )
        ans = AnswerRecord(
            id=question.id,
            answer=ans_text,
            citations=[],
            status="insufficient_evidence",
            timing_ms=elapsed_ms,
        )
        return ans, trace, model_calls

    if val.warnings:
        logger.info("[%s] Validation warnings: %s", question.id, "; ".join(val.warnings))

    # Tag trace passages selected for citation
    cited_eid_set = set(val.evidence_ids)
    for p in trace.passages:
        p.selected_for_citation = p.evidence_id in cited_eid_set

    ans = AnswerRecord(
        id=question.id,
        answer=val.answer,
        citations=val.citations,
        status=val.status,
        timing_ms=elapsed_ms,
    )
    return ans, trace, model_calls


def run_pipeline(
    config: AppConfig,
    retriever: HybridRetriever | None = None,
    llm_client: OllamaClient | None = None,
) -> PipelineSummary:
    """
    Execute the complete QA pipeline over ``config.questions_path`` and
    write ``config.output_path`` and ``config.trace_path`` incrementally.
    """
    if config.questions_path is None or not config.questions_path.is_file():
        raise FileNotFoundError(
            f"Questions JSONL file not found: {config.questions_path}"
        )

    t_start = time.perf_counter()

    # Load shared models & index once per process
    if retriever is None:
        embedder = get_embedder(config.embedding_model)
        retriever = HybridRetriever.from_corpus(
            config, embedder=embedder, use_cache=True, extract_tables=True
        )
    if llm_client is None:
        llm_client = OllamaClient.from_config(config)

    questions = load_questions(config.questions_path)
    logger.info(
        "Loaded %d questions from %s (model=%s, url=%s)",
        len(questions),
        config.questions_path,
        llm_client.model,
        llm_client.base_url,
    )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.trace_path.parent.mkdir(parents=True, exist_ok=True)

    summary = PipelineSummary(total_questions=len(questions))

    # Overwrite output files cleanly on each run; flush incrementally per question
    with (
        open(config.output_path, "w", encoding="utf-8") as out_fh,
        open(config.trace_path, "w", encoding="utf-8") as trace_fh,
    ):
        for idx, q in enumerate(questions, start=1):
            logger.info("[%d/%d] Processing question id=%s", idx, len(questions), q.id)
            try:
                ans, trace, calls = process_single_question(
                    q, retriever, llm_client, config
                )
                summary.total_model_calls += calls
                if ans.status == "insufficient_evidence":
                    summary.abstained += 1
                else:
                    summary.succeeded += 1
            except Exception as exc:
                logger.error("[%s] Question failed: %s", q.id, exc)
                summary.failed += 1
                ans = AnswerRecord(
                    id=q.id,
                    answer=f"Processing error for question {q.id}: {exc}",
                    citations=[],
                    status="error",
                )
                trace = TraceRecord(
                    id=q.id,
                    passages=[],
                    model_name=llm_client.model,
                    model_calls=0,
                    error=str(exc),
                )

            out_fh.write(ans.to_json_line() + "\n")
            out_fh.flush()
            trace_fh.write(trace.to_json_line() + "\n")
            trace_fh.flush()

    summary.total_seconds = round(time.perf_counter() - t_start, 2)
    logger.info(
        "Pipeline complete: total=%d, answered/conditional=%d, abstained=%d, "
        "failed=%d, model_calls=%d, elapsed=%.2fs",
        summary.total_questions,
        summary.succeeded,
        summary.abstained,
        summary.failed,
        summary.total_model_calls,
        summary.total_seconds,
    )
    return summary
