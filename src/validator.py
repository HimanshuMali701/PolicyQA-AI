"""
Citation validation, deterministic JSON recovery, and consistency checks (Phase 5).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from .prompts import EvidenceItem
from .schemas import AnswerRecord, Citation, RetrievalPlan

SUPPORTED_STATUSES: frozenset[str] = frozenset(
    {"answered", "conditional", "insufficient_evidence"}
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?")

_ABSTENTION_PHRASE_RE = re.compile(
    r"\b(?:not\s+(?:definitively\s+)?known|not\s+provided|not\s+mentioned|"
    r"not\s+establish(?:ed)?|cannot\s+be\s+determined|does\s+not\s+(?:specify|cover|contain)|"
    r"do\s+not\s+(?:specify|cover|contain|establish)|no\s+information\s+(?:is\s+)?available)\b",
    re.IGNORECASE,
)
_SPECULATION_PHRASE_RE = re.compile(
    r"\b(?:however,\s+(?:based\s+on|generally|typically|usually)|"
    r"it\s+is\s+(?:likely|probable)|generally\s+speaking)\b",
    re.IGNORECASE,
)
_EXCLUSIVITY_IN_SOURCE_RE = re.compile(
    r"\b(?:not\s+both|either\s+\w+.*?\s+or\s+|cannot\s+be\s+opted\s+together|"
    r"only\s+one\s+of|mutually\s+exclusive)\b",
    re.IGNORECASE,
)
_AFFIRMATIVE_BOTH_RE = re.compile(
    r"^\s*yes\b|\bcan\s+(?:take|opt\s+for|choose|avail)\s+both\b",
    re.IGNORECASE,
)


@dataclass
class ValidationResult:
    """Outcome of validating a raw LLM response against prompt evidence."""

    is_valid: bool
    status: str = "insufficient_evidence"
    answer: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_llm_json(raw_text: str) -> dict[str, Any] | None:
    """
    Deterministically recover a JSON object from raw LLM output.

    * Strips Markdown code fences (`` ```json ... ``` ``).
    * Falls back to extracting the first balanced ``{...}`` block.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None

    cleaned = raw_text.strip()
    fence_m = _FENCE_RE.search(cleaned)
    if fence_m:
        cleaned = fence_m.group(1).strip()

    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass

    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start : idx + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        return None
    return None


def _check_numerical_grounding(
    answer: str,
    cited_items: Sequence[EvidenceItem],
    question_text: str = "",
) -> list[str]:
    """
    Lightweight warning check: flag numbers in ``answer`` that do not appear
    verbatim (after comma normalization) in cited evidence or the question.
    Treated as warnings only—never rejects valid derived calculations.
    """
    if not cited_items:
        return []
    source_blob = " ".join(
        [question_text] + [it.raw_text or it.text for it in cited_items]
    ).replace(",", "")
    ans_clean = answer.replace(",", "")
    warnings: list[str] = []
    for num in set(_NUM_RE.findall(ans_clean)):
        if len(num) <= 1:
            continue
        if num not in source_blob:
            warnings.append(
                f"Number '{num}' in answer not found verbatim in cited evidence (may be derived)."
            )
    return warnings


def validate_llm_response(
    raw_text: str,
    evidence_items: Sequence[EvidenceItem],
    question_text: str = "",
    plan: RetrievalPlan | None = None,
) -> ValidationResult:
    """
    Validate raw LLM JSON output against ``evidence_items`` and ``plan``.
    """
    parsed = parse_llm_json(raw_text)
    if parsed is None:
        return ValidationResult(
            is_valid=False,
            errors=["Response is not a valid JSON object."],
        )

    errors: list[str] = []
    warnings: list[str] = []
    status = parsed.get("status")
    answer = parsed.get("answer")
    raw_eids = parsed.get("evidence_ids")

    if not isinstance(status, str) or status not in SUPPORTED_STATUSES:
        errors.append(
            f"Unsupported status '{status}'; must be one of {sorted(SUPPORTED_STATUSES)}."
        )

    if not isinstance(answer, str) or not answer.strip():
        errors.append("Field 'answer' must be a non-empty string.")
        answer_str = ""
    else:
        answer_str = answer.strip()

    if not isinstance(raw_eids, list) or not all(isinstance(x, str) for x in raw_eids):
        errors.append("Field 'evidence_ids' must be a list of strings.")
        eid_list: list[str] = []
    else:
        eid_list = [x.strip() for x in raw_eids if x.strip()]

    by_id = {it.evidence_id: it for it in evidence_items}
    invalid_ids = [eid for eid in eid_list if eid not in by_id]
    if invalid_ids:
        errors.append(
            f"Fabricated or unknown evidence_ids: {invalid_ids}. Valid IDs: {list(by_id.keys())}."
        )

    if status in ("answered", "conditional") and not eid_list:
        if evidence_items:
            errors.append(
                f"Status '{status}' requires at least one supporting evidence_id."
            )

    # Status-answer consistency & speculation checks
    if answer_str and status == "answered" and _ABSTENTION_PHRASE_RE.search(answer_str):
        errors.append(
            "Answer states information is not known/provided, which contradicts status='answered'. "
            "Use status='insufficient_evidence', evidence_ids=[], and stop without speculation."
        )

    if answer_str and status == "insufficient_evidence" and _SPECULATION_PHRASE_RE.search(answer_str):
        errors.append(
            "Insufficient-evidence response contains speculative 'However...' or general claims; "
            "state only what is missing and stop."
        )

    # Prohibition / exclusivity contradiction check on valid cited items
    if answer_str and eid_list and not invalid_ids:
        cited_blob = " ".join(by_id[eid].text for eid in eid_list)
        if _EXCLUSIVITY_IN_SOURCE_RE.search(cited_blob) and _AFFIRMATIVE_BOTH_RE.search(answer_str):
            errors.append(
                "Cited evidence states an 'either/or' or 'not both' prohibition, "
                "contradicting an affirmative 'Yes / both' answer."
            )

    # Multi-group comparison coverage check
    if (
        plan is not None
        and status == "answered"
        and any(i in plan.intents for i in ("edition_comparison", "product_comparison"))
        and len(plan.retrieval_groups) >= 2
        and eid_list
        and not invalid_ids
    ):
        cited_groups = {by_id[eid].retrieval_group for eid in eid_list if by_id[eid].retrieval_group}
        if len(cited_groups) < 2:
            warnings.append(
                f"Comparison question cited only group(s) {sorted(cited_groups)} out of {len(plan.retrieval_groups)}."
            )

    if errors:
        return ValidationResult(
            is_valid=False,
            status=status if isinstance(status, str) else "insufficient_evidence",
            answer=answer_str,
            evidence_ids=eid_list,
            errors=errors,
            warnings=warnings,
        )

    citations: list[Citation] = []
    seen_pairs: set[tuple[str, int]] = set()
    cited_items: list[EvidenceItem] = []

    if status != "insufficient_evidence":
        for eid in eid_list:
            item = by_id[eid]
            cited_items.append(item)
            pair = (item.doc, item.page)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                citations.append(Citation(doc=item.doc, page=item.page))

    warnings.extend(_check_numerical_grounding(answer_str, cited_items, question_text))

    return ValidationResult(
        is_valid=True,
        status=status,
        answer=answer_str,
        evidence_ids=eid_list if status != "insufficient_evidence" else [],
        citations=citations,
        warnings=warnings,
    )


def validate_answer(answer: AnswerRecord) -> list[str]:
    """Basic structural validation for an ``AnswerRecord``."""
    warnings: list[str] = []
    if not answer.id:
        warnings.append("AnswerRecord missing id")
    if not answer.answer.strip():
        warnings.append("AnswerRecord has empty answer")
    for c in answer.citations:
        if not c.doc.endswith(".pdf") or c.page < 1:
            warnings.append(f"Invalid citation: {c}")
    return warnings


# ── Stage 1 extracted-evidence validation (Phase 6) ──────────────────


def _norm_for_quote_match(text: str) -> str:
    txt = (
        text.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace(",", "")
    )
    return re.sub(r"\s+", " ", txt).strip().lower()


def _quote_matches_source(quote: str, source_text: str) -> bool:
    """
    Verify that ``quote`` is grounded in ``source_text`` via normalized
    substring match or >= 60% content-token overlap (for minor OCR spacing).
    """
    nq = _norm_for_quote_match(quote)
    ns = _norm_for_quote_match(source_text)
    if not nq or not ns:
        return False
    if nq in ns:
        return True
    q_toks = [t for t in re.findall(r"[a-z0-9%]+", nq) if len(t) >= 2]
    if not q_toks:
        return False
    s_toks = set(re.findall(r"[a-z0-9%]+", ns))
    hits = sum(1 for t in q_toks if t in s_toks)
    return (hits / len(q_toks)) >= 0.60


@dataclass
class Stage1ValidationResult:
    """Outcome of validating Stage 1 extracted facts against source passages."""

    is_valid: bool
    sufficient_evidence: bool = True
    missing_information: str = ""
    validated_facts: list[dict[str, Any]] = field(default_factory=list)
    rejected_facts: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_stage1_extraction(
    raw_text: str,
    evidence_items: Sequence[EvidenceItem],
    question_text: str = "",
) -> Stage1ValidationResult:
    """
    Validate Stage 1 structured evidence extraction:
    - Verifies ``evidence_id`` exists in ``evidence_items``.
    - Verifies ``quote`` appears in the cited source passage.
    - Checks numbers in ``fact`` against the cited source passage.
    """
    parsed = parse_llm_json(raw_text)
    if parsed is None:
        return Stage1ValidationResult(
            is_valid=False,
            warnings=["Stage 1 output is not valid JSON."],
        )

    sufficient = bool(parsed.get("sufficient_evidence", False))
    missing = str(parsed.get("missing_information") or "").strip()
    raw_facts = parsed.get("extracted_facts")
    if not isinstance(raw_facts, list):
        return Stage1ValidationResult(
            is_valid=False,
            warnings=["Stage 1 output missing 'extracted_facts' list."],
        )

    by_id = {it.evidence_id: it for it in evidence_items}
    validated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    warnings: list[str] = []

    for entry in raw_facts:
        if not isinstance(entry, dict):
            continue
        eid = str(entry.get("evidence_id") or "").strip()
        quote = str(entry.get("quote") or "").strip()
        fact = str(entry.get("fact") or "").strip()
        cond = str(entry.get("conditions_and_exceptions") or "").strip()

        item = by_id.get(eid)
        if item is None:
            rejected.append({"entry": entry, "reason": f"Unknown evidence_id '{eid}'"})
            warnings.append(f"Stage 1 rejected unknown evidence_id '{eid}'.")
            continue

        source_combined = f"{item.raw_text}\n{item.text}"
        if not _quote_matches_source(quote, source_combined):
            rejected.append({"entry": entry, "reason": f"Quote not found in {eid}"})
            warnings.append(f"Stage 1 rejected ungrounded quote for {eid}.")
            continue

        num_warns = _check_numerical_grounding(fact, [item], question_text)
        warnings.extend(num_warns)

        validated.append({
            "evidence_id": eid,
            "doc": item.doc,
            "page": item.page,
            "edition": item.edition,
            "quote": quote,
            "fact": fact,
            "conditions_and_exceptions": cond,
        })

    return Stage1ValidationResult(
        is_valid=True,
        sufficient_evidence=sufficient,
        missing_information=missing,
        validated_facts=validated,
        rejected_facts=rejected,
        warnings=warnings,
    )
