"""
Data schemas for PolicyQA-AI.

All models are plain dataclasses, JSON-serialisable via their
``to_dict`` / ``from_dict`` helpers.  No heavy validation framework
is imported.

**Reference-answer leakage prevention**: ``QuestionRecord.from_dict``
deliberately strips ``answer`` and ``sources`` fields so they can
never reach the QA pipeline.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


# ── helpers ──────────────────────────────────────────────────────────

def _stable_id(*parts: str) -> str:
    """SHA-256-based deterministic chunk/page ID (first 16 hex chars)."""
    h = hashlib.sha256("|".join(parts).encode("utf-8"))
    return h.hexdigest()[:16]


# ── Document metadata ───────────────────────────────────────────────

@dataclass
class DocumentMetadata:
    """Metadata for one unique document in the corpus."""

    doc_id: str                            # short stable key
    pdf_filename: str                      # exact PDF name
    txt_filename: str | None = None        # matching TXT file, if any
    doc_type: str = "policy"               # "policy" | "regulation"
    insurer: str | None = None
    product_name: str | None = None
    product_aliases: list[str] = field(default_factory=list)
    uin: str | None = None
    edition: str | None = None             # "v1", "v2", etc.
    uin_version: int | None = None         # version digit from UIN
    filing_fy: str | None = None           # e.g. "2022-23"
    effective_date: str | None = None      # ISO date, if known exactly
    regulatory_issue_date: str | None = None
    regulatory_effective_date: str | None = None
    metadata_source_pages: list[int] = field(default_factory=list)
    provenance_notes: list[str] = field(default_factory=list)

    # --- serialisation ---

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != []}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DocumentMetadata:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})


# ── Page record ─────────────────────────────────────────────────────

@dataclass
class PageRecord:
    """One physical PDF page worth of extracted text."""

    page_id: str                # deterministic
    doc_id: str
    pdf_filename: str
    page_number: int            # physical page, 1-based
    raw_text: str               # original extracted text (evidence)
    clean_text: str             # preprocessed for retrieval
    word_count: int = 0

    def __post_init__(self) -> None:
        if not self.page_id:
            self.page_id = _stable_id(self.pdf_filename, str(self.page_number))
        if self.word_count == 0:
            self.word_count = len(self.clean_text.split())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Chunk record ────────────────────────────────────────────────────

@dataclass
class ChunkRecord:
    """A retrieval-sized passage derived from one page."""

    chunk_id: str               # deterministic
    doc_id: str
    pdf_filename: str
    page_number: int            # physical page it belongs to
    chunk_index: int            # 0-based index within the page
    text: str                   # normalised retrieval text
    raw_text: str               # verbatim source passage (evidence)
    word_count: int = 0
    section_heading: str = ""   # inherited heading, if any
    page_id: str = ""

    def __post_init__(self) -> None:
        if not self.chunk_id:
            self.chunk_id = _stable_id(
                self.pdf_filename, str(self.page_number), str(self.chunk_index)
            )
        if not self.page_id:
            self.page_id = _stable_id(self.pdf_filename, str(self.page_number))
        if self.word_count == 0:
            self.word_count = len(self.text.split())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Retrieval window (Phase 2) ──────────────────────────────────────

@dataclass
class RetrievalWindow:
    """A token-bounded retrieval unit derived from one ``ChunkRecord``."""

    window_id: str              # deterministic
    parent_chunk_id: str        # parent ChunkRecord.chunk_id
    doc_id: str
    pdf_filename: str
    page_number: int            # physical PDF page, 1-based
    window_index: int           # 0-based index within the parent chunk
    text: str                   # normalized retrieval text (no query prefix)
    raw_text: str               # original source evidence text
    section_heading: str = ""
    token_count: int = 0
    char_start: int = 0
    char_end: int = 0
    is_table_derived: bool = False

    def __post_init__(self) -> None:
        if not self.window_id:
            self.window_id = _stable_id(
                self.parent_chunk_id,
                str(self.window_index),
                "tbl" if self.is_table_derived else "txt",
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RetrievalWindow:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})


# ── Question record (input) ─────────────────────────────────────────

@dataclass
class QuestionRecord:
    """An input question – deliberately stripped of reference answers."""

    id: str
    question: str
    # Additional context fields that some questions may carry
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- leakage-safe factory ----

    _BLOCKED_KEYS: frozenset[str] = frozenset({"answer", "sources"})

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> QuestionRecord:
        """
        Build from a JSON dict, **stripping** ``answer`` and ``sources``
        to prevent reference-answer leakage into the QA pipeline.
        """
        qid = d.get("id", "")
        question = d.get("question", "")
        extra = {
            k: v for k, v in d.items()
            if k not in ("id", "question") and k not in cls._BLOCKED_KEYS
        }
        return cls(id=qid, question=question, extra=extra)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "question": self.question}
        out.update(self.extra)
        return out


# ── Output schemas (Phase 2+) ───────────────────────────────────────

@dataclass
class RetrievedPassage:
    """A passage retrieved for a question."""

    doc: str               # PDF filename
    page: int              # physical page number
    text: str              # passage text
    score: float = 0.0
    chunk_id: str = ""
    window_id: str = ""
    dense_score: float = 0.0
    sparse_score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    expanded: bool = False
    evidence_id: str | None = None
    retrieval_group: str | None = None
    selected_for_citation: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Citation:
    """A citation pointing into the corpus."""

    doc: str               # PDF filename
    page: int              # physical page number

    def to_dict(self) -> dict[str, Any]:
        return {"doc": self.doc, "page": self.page}


@dataclass
class AnswerRecord:
    """Final answer for one question."""

    id: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    status: str | None = None
    timing_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
        }
        if self.status is not None:
            out["status"] = self.status
        if self.timing_ms is not None:
            out["timing_ms"] = self.timing_ms
        return out

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class TraceRecord:
    """Trace entry for one question – best passages first."""

    id: str
    passages: list[RetrievedPassage] = field(default_factory=list)
    resolved_product: str | None = None
    selected_editions: list[str] | None = None
    regulatory_applicability: str | None = None
    retrieval_groups: list[dict[str, Any]] | None = None
    resolution_reasons: list[str] | None = None
    assumptions: list[str] | None = None
    uncertainties: list[str] | None = None
    model_name: str | None = None
    model_calls: int | None = None
    timing_ms: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "passages": [p.to_dict() for p in self.passages],
        }
        for key in (
            "resolved_product",
            "selected_editions",
            "regulatory_applicability",
            "retrieval_groups",
            "resolution_reasons",
            "assumptions",
            "uncertainties",
            "model_name",
            "model_calls",
            "timing_ms",
            "error",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ── Phase 3: Resolution & retrieval planning schemas ────────────────

@dataclass
class ExtractedContext:
    """Deterministic context extracted from question text & customer fields."""

    insurer: str | None = None
    product_query: str | None = None
    explicit_uin: str | None = None
    explicit_edition: str | None = None
    purchase_date: str | None = None          # ISO YYYY-MM-DD
    last_renewal_date: str | None = None      # ISO YYYY-MM-DD
    purchase_date_precision: str | None = None     # "day" | "month" | "year"
    last_renewal_date_precision: str | None = None # "day" | "month" | "year"
    policy_tenure_years: int | None = None
    renewal_frequency: str | None = None
    sum_insured: str | None = None
    addons: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    raw_extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalGroup:
    """A single metadata-scoped retrieval group within a ``RetrievalPlan``."""

    group_id: str
    purpose: str
    allowed_doc_ids: list[str]
    query: str
    doc_type: str = "any"                     # "policy" | "regulation" | "any"
    requested_count: int = 4
    token_budget: int = 1500
    applicability_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalPlan:
    """Structured resolution and multi-group retrieval plan."""

    original_question: str
    extracted_context: ExtractedContext
    intents: list[str]
    product_status: str                       # identified | ambiguous | absent_from_corpus | unspecified
    resolved_products: list[str]
    edition_status: str                       # confirmed | inferred | uncertain | not_applicable
    resolved_editions: list[dict[str, Any]]
    regulatory_status: str                    # applicable | not_applicable | uncertain | general_regulatory_question | not_relevant
    regulatory_details: list[dict[str, Any]]
    retrieval_groups: list[RetrievalGroup]
    assumptions: list[str] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    resolution_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d
