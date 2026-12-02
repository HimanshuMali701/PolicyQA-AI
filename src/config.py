"""
Configuration module for PolicyQA-AI.

Centralises all runtime settings: paths, model endpoints, chunking
parameters and reference-date defaults.  Values come from environment
variables, CLI arguments or hard-coded defaults – never from the corpus
or practice answers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Reference date – assessment says "assume all questions are asked on
# 1 December 2026"
# ---------------------------------------------------------------------------
REFERENCE_DATE: date = date(2026, 12, 1)

# ---------------------------------------------------------------------------
# Chunking defaults (Phase 1 – tuned for insurance documents)
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_TARGET_WORDS: int = 215        # midpoint of 180–250
DEFAULT_CHUNK_MIN_WORDS: int = 60            # don't create tiny chunks
DEFAULT_CHUNK_MAX_WORDS: int = 280           # hard upper bound
DEFAULT_CHUNK_OVERLAP_WORDS: int = 40        # midpoint of 30–50
DEFAULT_MAX_EMBEDDING_TOKENS: int = 512      # typical small-model limit

# ---------------------------------------------------------------------------
# Phase 2: Embedding, token-aware windows, and hybrid retrieval defaults
# ---------------------------------------------------------------------------
DEFAULT_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_BATCH_SIZE: int = 16
DEFAULT_BGE_QUERY_INSTRUCTION: str = (
    "Represent this sentence for searching relevant passages: "
)
DEFAULT_WINDOW_TARGET_TOKENS: int = 350
DEFAULT_WINDOW_MAX_TOKENS: int = 440         # leaves headroom for special tokens + metadata
DEFAULT_WINDOW_OVERLAP_TOKENS: int = 50
DEFAULT_RRF_K: int = 60
DEFAULT_DENSE_TOP_K: int = 30
DEFAULT_SPARSE_TOP_K: int = 30
DEFAULT_FUSED_TOP_K: int = 18
DEFAULT_FINAL_TOP_K: int = 8
DEFAULT_EVIDENCE_TOKEN_BUDGET: int = 3000
INDEX_FORMAT_VERSION: str = "2.0"

# ---------------------------------------------------------------------------
# Phase 4: Local LLM (Ollama) generation defaults
# ---------------------------------------------------------------------------
DEFAULT_LLM_BASE_URL: str = "http://localhost:11434"
DEFAULT_LLM_MODEL: str = "gemma3:1b"
DEFAULT_LLM_TEMPERATURE: float = 0.0
DEFAULT_LLM_MAX_TOKENS: int = 640
DEFAULT_LLM_NUM_CTX: int = 4096
DEFAULT_LLM_TIMEOUT_SECONDS: int = 240
DEFAULT_ENABLE_TWO_STAGE: bool = False

# ---------------------------------------------------------------------------
# Page-marker regex used in extracted text files
# ---------------------------------------------------------------------------
PAGE_MARKER_PATTERN: str = r"^---\s*page\s+(\d+)\s*---\s*$"

# ---------------------------------------------------------------------------
# Cache / index directory (created automatically on first run)
# ---------------------------------------------------------------------------
DEFAULT_CACHE_DIR_NAME: str = ".cache"


@dataclass
class AppConfig:
    """Immutable-ish runtime configuration for a single pipeline run."""

    # Paths
    corpus_dir: Path = field(default_factory=lambda: Path("corpus"))
    questions_path: Path | None = None
    output_path: Path = field(default_factory=lambda: Path("answers.jsonl"))
    trace_path: Path = field(default_factory=lambda: Path("trace.jsonl"))
    cache_dir: Path = field(default_factory=lambda: Path(DEFAULT_CACHE_DIR_NAME))

    # LLM
    llm_base_url: str = field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)
    )
    llm_model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL)
    )
    llm_temperature: float = DEFAULT_LLM_TEMPERATURE
    llm_max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    llm_num_ctx: int = DEFAULT_LLM_NUM_CTX
    llm_timeout_seconds: int = field(
        default_factory=lambda: int(
            os.environ.get("LLM_TIMEOUT_SECONDS", str(DEFAULT_LLM_TIMEOUT_SECONDS))
        )
    )
    enable_two_stage: bool = field(
        default_factory=lambda: os.environ.get("ENABLE_TWO_STAGE", "").lower()
        in ("1", "true", "yes")
    )

    # Chunking
    chunk_target_words: int = DEFAULT_CHUNK_TARGET_WORDS
    chunk_min_words: int = DEFAULT_CHUNK_MIN_WORDS
    chunk_max_words: int = DEFAULT_CHUNK_MAX_WORDS
    chunk_overlap_words: int = DEFAULT_CHUNK_OVERLAP_WORDS
    max_embedding_tokens: int = DEFAULT_MAX_EMBEDDING_TOKENS

    # Embedding & retrieval windows (Phase 2)
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    query_instruction: str = DEFAULT_BGE_QUERY_INSTRUCTION
    window_target_tokens: int = DEFAULT_WINDOW_TARGET_TOKENS
    window_max_tokens: int = DEFAULT_WINDOW_MAX_TOKENS
    window_overlap_tokens: int = DEFAULT_WINDOW_OVERLAP_TOKENS

    # Hybrid retrieval & evidence budget (Phase 2)
    rrf_k: int = DEFAULT_RRF_K
    dense_top_k: int = DEFAULT_DENSE_TOP_K
    sparse_top_k: int = DEFAULT_SPARSE_TOP_K
    fused_top_k: int = DEFAULT_FUSED_TOP_K
    final_top_k: int = DEFAULT_FINAL_TOP_K
    evidence_token_budget: int = DEFAULT_EVIDENCE_TOKEN_BUDGET

    # Reference date
    reference_date: date = REFERENCE_DATE

    # --------------- derived helpers ---------------

    @property
    def pdf_dir(self) -> Path:
        return self.corpus_dir / "pdf"

    @property
    def text_dir(self) -> Path:
        return self.corpus_dir / "text"

    def ensure_cache(self) -> Path:
        """Create the cache directory if it doesn't exist and return it."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir
