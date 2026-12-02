"""
Metadata-aware hybrid retrieval engine for PolicyQA-AI (Phase 2).

Combines:
* Token-aware retrieval windows (respecting embedding model max length).
* Dense retrieval using ``BAAI/bge-small-en-v1.5`` on CPU (NumPy float32).
* Sparse retrieval using BM25 (``rank_bm25.BM25Okapi``) with insurance-
  preserving tokenization.
* Reciprocal Rank Fusion (RRF, default k=60) over metadata-filtered candidates.
* Controlled context expansion, overlap deduplication, and token-budgeting.
* Portable local index caching in ``.cache/`` using NumPy + JSON/JSONL.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import (
    WindowBuildStats,
    build_retrieval_windows,
    chunk_corpus,
    extract_table_windows_for_corpus,
)
from .config import (
    AppConfig,
    DEFAULT_EMBEDDING_MODEL,
    INDEX_FORMAT_VERSION,
)
from .ingestion import ingest_corpus
from .metadata import build_metadata_registry
from .schemas import (
    ChunkRecord,
    DocumentMetadata,
    QuestionRecord,
    RetrievalWindow,
    RetrievedPassage,
)

logger = logging.getLogger(__name__)

# ── Preprocessing version for cache invalidation ────────────────────
_PREPROCESSING_VERSION = "2.0"

# ── Process-level embedding model singleton ─────────────────────────
_EMBEDDER_CACHE: dict[str, Any] = {}


class EmbedderProtocol(Protocol):
    """Minimal interface expected from an embedding model (or test mock)."""

    tokenizer: Any

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        ...


def get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbedderProtocol:
    """
    Load and cache the SentenceTransformer model on CPU once per process.
    """
    if model_name in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[model_name]

    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    logger.info("Loading embedding model %s on CPU...", model_name)
    try:
        model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name, device="cpu")
    elapsed = time.perf_counter() - t0
    logger.info("Loaded embedding model %s in %.2fs", model_name, elapsed)

    _EMBEDDER_CACHE[model_name] = model
    return model


# ── BM25 tokenization ───────────────────────────────────────────────

# Preserves section numbers (3.1.2), exclusion codes (Excl01), percentages (20%),
# hyphenated terms (pre-existing, 30-day), UINs, and Devanagari characters.
_BM25_TOKEN_RE = re.compile(
    r"[a-z0-9\u0900-\u097f]+(?:[./-][a-z0-9\u0900-\u097f]+)*%?"
)
_COMMA_NUM_RE = re.compile(r"(?<=\d),(?=\d)")


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Consistent, domain-preserving tokenizer for BM25 documents and queries.

    * Normalizes case and strips commas inside numbers (``5,00,000`` -> ``500000``).
    * Preserves UINs, exclusion codes, percentages, section numbers, and
      hyphenated terms.
    * Also emits split sub-tokens for hyphen/slash compounds so ``pre-existing``
      matches both ``pre-existing`` and ``pre existing``.
    * Does NOT perform aggressive stemming or stop-word removal.
    """
    if not text:
        return []

    norm = _COMMA_NUM_RE.sub("", text.lower())
    norm = norm.replace("₹", " rs ")
    raw_tokens = _BM25_TOKEN_RE.findall(norm)

    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "-" in tok or "/" in tok:
            for sub in re.split(r"[-/]", tok):
                if sub and sub != tok:
                    tokens.append(sub)
    return tokens


# ── Metadata filtering ──────────────────────────────────────────────


@dataclass
class RetrievalFilter:
    """Metadata filters applied BEFORE top-k candidate selection."""

    allowed_doc_ids: set[str] | None = None
    allowed_pdf_filenames: set[str] | None = None
    doc_types: set[str] | None = None         # e.g. {"policy"} or {"regulation"}
    insurers: set[str] | None = None          # matched case-insensitively
    products: set[str] | None = None          # matched against product_name / aliases
    editions: set[str] | None = None          # e.g. {"v1", "v2"}

    def is_unrestricted(self) -> bool:
        return not any(
            [
                self.allowed_doc_ids,
                self.allowed_pdf_filenames,
                self.doc_types,
                self.insurers,
                self.products,
                self.editions,
            ]
        )


def resolve_eligible_doc_ids(
    registry: Sequence[DocumentMetadata],
    filt: RetrievalFilter | None,
) -> set[str]:
    """Return the set of ``doc_id`` values matching ``filt``."""
    if filt is None or filt.is_unrestricted():
        return {m.doc_id for m in registry}

    eligible: set[str] = set()
    insurers_lc = {s.lower() for s in filt.insurers} if filt.insurers else None
    products_lc = {s.lower() for s in filt.products} if filt.products else None
    editions_lc = {s.lower() for s in filt.editions} if filt.editions else None
    doc_types_lc = {s.lower() for s in filt.doc_types} if filt.doc_types else None

    for meta in registry:
        if filt.allowed_doc_ids is not None and meta.doc_id not in filt.allowed_doc_ids:
            continue
        if (
            filt.allowed_pdf_filenames is not None
            and meta.pdf_filename not in filt.allowed_pdf_filenames
        ):
            continue
        if doc_types_lc is not None and meta.doc_type.lower() not in doc_types_lc:
            continue
        if insurers_lc is not None:
            ins_val = (meta.insurer or "").lower()
            if not any(q in ins_val or ins_val == q for q in insurers_lc if q):
                continue
        if products_lc is not None:
            names = [meta.product_name or ""] + list(meta.product_aliases)
            names_lc = [n.lower() for n in names if n]
            if not any(
                q == n or q in n
                for q in products_lc
                for n in names_lc
            ):
                continue
        if editions_lc is not None:
            ed_val = (meta.edition or "").lower()
            uin_ver = f"v{meta.uin_version}" if meta.uin_version is not None else ""
            if ed_val not in editions_lc and uin_ver not in editions_lc:
                continue
        eligible.add(meta.doc_id)

    return eligible


# ── Query construction ──────────────────────────────────────────────

_RELEVANT_EXTRA_KEYS = (
    "product",
    "product_name",
    "insurer",
    "addons",
    "add_ons",
    "addon",
    "add_on",
    "sum_insured",
    "edition",
    "purchase_date",
    "renewal_date",
    "policy_start_date",
)


def build_retrieval_queries(
    question: QuestionRecord | str,
    include_context: bool = True,
) -> tuple[str, str]:
    """
    Construct ``(semantic_query, lexical_query)`` from a question.

    * Uses the original question as the primary semantic query.
    * Enriches the lexical query with structured customer context fields
      (product, insurer, add-ons, sum insured) when available and not
      already present in the question text.
    * Never accesses ``answer`` or ``sources``.
    """
    if isinstance(question, str):
        clean_q = re.sub(r"\s+", " ", question).strip()
        return clean_q, clean_q

    q_text = re.sub(r"\s+", " ", question.question).strip()
    if not include_context or not question.extra:
        return q_text, q_text

    q_lower = q_text.lower()
    context_parts: list[str] = []
    for key in _RELEVANT_EXTRA_KEYS:
        val = question.extra.get(key)
        if val is None or val == "" or val == []:
            continue
        if isinstance(val, (list, tuple)):
            val_str = ", ".join(str(v).strip() for v in val if v)
        else:
            val_str = str(val).strip()
        if not val_str:
            continue
        if val_str.lower() not in q_lower:
            context_parts.append(val_str)

    if not context_parts:
        return q_text, q_text

    lexical_query = f"{q_text} {' '.join(context_parts)}".strip()
    return q_text, lexical_query


# ── Dense & Sparse Indexes ──────────────────────────────────────────


class DenseIndex:
    """Lightweight NumPy float32 cosine-similarity index."""

    def __init__(self, embeddings: np.ndarray) -> None:
        if embeddings.size == 0:
            self.embeddings = np.zeros((0, 0), dtype=np.float32)
        else:
            arr = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            self.embeddings = (arr / norms).astype(np.float32)

    def search(
        self,
        query_embedding: np.ndarray,
        candidate_indices: Sequence[int],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """
        Return ``(window_idx, cosine_score)`` sorted deterministically.
        Filtering happens via ``candidate_indices`` BEFORE top-k selection.
        """
        if self.embeddings.shape[0] == 0 or not candidate_indices or top_k <= 0:
            return []

        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        idx_arr = np.asarray(candidate_indices, dtype=np.int64)
        sub_matrix = self.embeddings[idx_arr]
        scores = sub_matrix @ q

        paired = [
            (int(idx_arr[i]), float(scores[i]))
            for i in range(len(idx_arr))
        ]
        paired.sort(key=lambda item: (-item[1], item[0]))
        return paired[:top_k]


class SparseIndex:
    """BM25Okapi keyword index over retrieval windows."""

    def __init__(self, windows: Sequence[RetrievalWindow]) -> None:
        self._size = len(windows)
        if self._size == 0:
            self._bm25 = None
        else:
            tokenized_corpus = [tokenize_for_bm25(w.text) for w in windows]
            self._bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query_text: str,
        candidate_indices: Sequence[int],
        top_k: int,
    ) -> list[tuple[int, float]]:
        """
        Return ``(window_idx, bm25_score)`` for positive-scoring candidates.
        Excludes zero-score candidates and filters before top-k selection.
        """
        if self._bm25 is None or not candidate_indices or top_k <= 0:
            return []

        q_tokens = tokenize_for_bm25(query_text)
        if not q_tokens:
            return []

        all_scores = self._bm25.get_scores(q_tokens)
        paired = [
            (idx, float(all_scores[idx]))
            for idx in candidate_indices
            if float(all_scores[idx]) > 0.0
        ]
        paired.sort(key=lambda item: (-item[1], item[0]))
        return paired[:top_k]


# ── Reciprocal Rank Fusion ──────────────────────────────────────────


@dataclass
class _FusedCandidate:
    window_idx: int
    rrf_score: float = 0.0
    dense_score: float = 0.0
    sparse_score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None


def reciprocal_rank_fusion(
    dense_results: Sequence[tuple[int, float]],
    sparse_results: Sequence[tuple[int, float]],
    k: int = 60,
    windows: Sequence[RetrievalWindow] | None = None,
) -> list[_FusedCandidate]:
    """
    Combine dense and sparse rankings via standard RRF:
        RRF(d) = 1 / (k + dense_rank) + 1 / (k + sparse_rank)
    Uses 1-based ranks and includes a term only when the candidate appears
    in that ranking.
    """
    merged: dict[int, _FusedCandidate] = {}

    for rank, (idx, score) in enumerate(dense_results, start=1):
        cand = merged.get(idx)
        if cand is None:
            cand = _FusedCandidate(window_idx=idx)
            merged[idx] = cand
        cand.dense_rank = rank
        cand.dense_score = score
        cand.rrf_score += 1.0 / (k + rank)

    for rank, (idx, score) in enumerate(sparse_results, start=1):
        cand = merged.get(idx)
        if cand is None:
            cand = _FusedCandidate(window_idx=idx)
            merged[idx] = cand
        cand.sparse_rank = rank
        cand.sparse_score = score
        cand.rrf_score += 1.0 / (k + rank)

    candidates = list(merged.values())

    if windows is not None:
        candidates.sort(
            key=lambda c: (
                -c.rrf_score,
                -c.dense_score,
                -c.sparse_score,
                windows[c.window_idx].pdf_filename,
                windows[c.window_idx].page_number,
                windows[c.window_idx].window_id,
            )
        )
    else:
        candidates.sort(
            key=lambda c: (
                -c.rrf_score,
                -c.dense_score,
                -c.sparse_score,
                c.window_idx,
            )
        )
    return candidates


# ── Index caching ───────────────────────────────────────────────────


def compute_corpus_fingerprint(config: AppConfig) -> str:
    """
    Compute a deterministic SHA-256 fingerprint of corpus filenames and
    text/PDF sizes so the cache invalidates whenever corpus files change.
    """
    h = hashlib.sha256()
    if config.pdf_dir.is_dir():
        for p in sorted(config.pdf_dir.iterdir()):
            if p.suffix.lower() == ".pdf":
                st = p.stat()
                h.update(f"pdf:{p.name}:{st.st_size}\n".encode("utf-8"))
    if config.text_dir.is_dir():
        for p in sorted(config.text_dir.iterdir()):
            if p.suffix.lower() == ".txt":
                data = p.read_bytes()
                h.update(f"txt:{p.name}:{len(data)}:".encode("utf-8"))
                h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def _cache_manifest(
    config: AppConfig,
    corpus_fp: str,
    window_count: int,
    embedding_dim: int,
) -> dict[str, Any]:
    return {
        "index_format_version": INDEX_FORMAT_VERSION,
        "preprocessing_version": _PREPROCESSING_VERSION,
        "corpus_fingerprint": corpus_fp,
        "embedding_model": config.embedding_model,
        "window_target_tokens": config.window_target_tokens,
        "window_max_tokens": config.window_max_tokens,
        "window_overlap_tokens": config.window_overlap_tokens,
        "max_embedding_tokens": config.max_embedding_tokens,
        "window_count": window_count,
        "embedding_dim": embedding_dim,
    }


def save_index_cache(
    cache_dir: Path,
    windows: Sequence[RetrievalWindow],
    embeddings: np.ndarray,
    manifest: dict[str, Any],
) -> None:
    """Persist embeddings (``embeddings.npy``), windows (``windows.jsonl``),
    and ``metadata.json`` to ``cache_dir``.  Never uses pickle.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / "embeddings.npy"
    win_path = cache_dir / "windows.jsonl"
    meta_path = cache_dir / "metadata.json"

    np.save(str(emb_path), np.asarray(embeddings, dtype=np.float32), allow_pickle=False)
    with open(win_path, "w", encoding="utf-8") as fh:
        for w in windows:
            fh.write(json.dumps(w.to_dict(), ensure_ascii=False) + "\n")
    meta_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Saved index cache (%d windows) to %s", len(windows), cache_dir)


def load_index_cache(
    cache_dir: Path,
    config: AppConfig,
    expected_fingerprint: str,
) -> tuple[list[RetrievalWindow], np.ndarray] | None:
    """
    Load and validate the cached index from ``cache_dir``.
    Returns ``None`` on missing, mismatched, or corrupted cache files.
    """
    emb_path = cache_dir / "embeddings.npy"
    win_path = cache_dir / "windows.jsonl"
    meta_path = cache_dir / "metadata.json"

    if not (emb_path.is_file() and win_path.is_file() and meta_path.is_file()):
        return None

    try:
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        required_matches = {
            "index_format_version": INDEX_FORMAT_VERSION,
            "preprocessing_version": _PREPROCESSING_VERSION,
            "corpus_fingerprint": expected_fingerprint,
            "embedding_model": config.embedding_model,
            "window_target_tokens": config.window_target_tokens,
            "window_max_tokens": config.window_max_tokens,
            "window_overlap_tokens": config.window_overlap_tokens,
            "max_embedding_tokens": config.max_embedding_tokens,
        }
        for key, expected_val in required_matches.items():
            if manifest.get(key) != expected_val:
                logger.info("Cache invalidated (%s changed)", key)
                return None

        embeddings = np.load(str(emb_path), allow_pickle=False)
        if embeddings.ndim != 2 or embeddings.dtype != np.float32:
            logger.warning("Corrupted cache embeddings shape/dtype; rebuilding")
            return None

        windows: list[RetrievalWindow] = []
        with open(win_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                windows.append(RetrievalWindow.from_dict(json.loads(line)))

        if embeddings.shape[0] != len(windows):
            logger.warning(
                "Cache mismatch (%d embeddings vs %d windows); rebuilding",
                embeddings.shape[0],
                len(windows),
            )
            return None

        if manifest.get("window_count") != len(windows):
            logger.warning("Cache window_count mismatch; rebuilding")
            return None

        return windows, embeddings
    except Exception as exc:
        logger.warning("Failed to load cache (%s); rebuilding", exc)
        return None


# ── Deduplication & controlled context expansion ────────────────────


def _token_jaccard(a: str, b: str) -> float:
    ta = set(tokenize_for_bm25(a))
    tb = set(tokenize_for_bm25(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _needs_continuation_expansion(window: RetrievalWindow) -> bool:
    """
    Heuristic: does this window look like an incomplete clause, split
    list/table, or mid-sentence boundary that benefits from neighbor context?
    """
    txt = window.text.strip()
    if not txt:
        return False
    if txt[-1] not in ".!?।\"')":
        return True
    for ch in txt:
        if ch.isalpha():
            if ch.islower():
                return True
            break
    if window.is_table_derived and window.token_count < 160:
        return True
    return False


# ── HybridRetriever ─────────────────────────────────────────────────


@dataclass
class IndexMetrics:
    """Timing and size measurements for index construction / loading."""

    loaded_from_cache: bool = False
    model_load_seconds: float = 0.0
    index_build_seconds: float = 0.0
    cache_load_seconds: float = 0.0
    window_stats: WindowBuildStats = field(default_factory=WindowBuildStats)
    table_windows_count: int = 0
    embedding_shape: tuple[int, int] = (0, 0)
    cache_size_bytes: int = 0


class HybridRetriever:
    """
    Metadata-aware hybrid retriever (Dense + BM25 + RRF).

    Usage:
        retriever = HybridRetriever.from_corpus(config)
        passages = retriever.search("What room am I allowed?", top_k=8)
    """

    def __init__(
        self,
        windows: Sequence[RetrievalWindow],
        embeddings: np.ndarray,
        registry: Sequence[DocumentMetadata],
        embedder: EmbedderProtocol,
        config: AppConfig | None = None,
        metrics: IndexMetrics | None = None,
    ) -> None:
        self.windows: list[RetrievalWindow] = list(windows)
        self.registry: list[DocumentMetadata] = list(registry)
        self.embedder = embedder
        self.config = config or AppConfig()
        self.metrics = metrics or IndexMetrics()

        self.dense_index = DenseIndex(embeddings)
        self.sparse_index = SparseIndex(self.windows)

        self._id_to_idx: dict[str, int] = {
            w.window_id: i for i, w in enumerate(self.windows)
        }
        self._page_to_indices: dict[tuple[str, int], list[int]] = {}
        for i, w in enumerate(self.windows):
            self._page_to_indices.setdefault(
                (w.pdf_filename, w.page_number), []
            ).append(i)

    @classmethod
    def from_corpus(
        cls,
        config: AppConfig,
        embedder: EmbedderProtocol | None = None,
        use_cache: bool = True,
        extract_tables: bool = True,
    ) -> HybridRetriever:
        """
        Build or load the hybrid index from ``config.corpus_dir``.
        """
        metrics = IndexMetrics()

        t_model = time.perf_counter()
        if embedder is None:
            embedder = get_embedder(config.embedding_model)
            metrics.model_load_seconds = time.perf_counter() - t_model

        registry = build_metadata_registry(config)
        corpus_fp = compute_corpus_fingerprint(config)

        if use_cache:
            t_cache = time.perf_counter()
            cached = load_index_cache(config.cache_dir, config, corpus_fp)
            if cached is not None:
                windows, embeddings = cached
                metrics.loaded_from_cache = True
                metrics.cache_load_seconds = time.perf_counter() - t_cache
                metrics.embedding_shape = (
                    (int(embeddings.shape[0]), int(embeddings.shape[1]))
                    if embeddings.ndim == 2
                    else (0, 0)
                )
                metrics.table_windows_count = sum(1 for w in windows if w.is_table_derived)
                metrics.cache_size_bytes = sum(
                    (config.cache_dir / f).stat().st_size
                    for f in ("embeddings.npy", "windows.jsonl", "metadata.json")
                    if (config.cache_dir / f).is_file()
                )
                logger.info(
                    "Loaded hybrid index from cache (%d windows) in %.3fs",
                    len(windows),
                    metrics.cache_load_seconds,
                )
                return cls(windows, embeddings, registry, embedder, config, metrics)

        # Cold build
        t_build = time.perf_counter()
        pages = ingest_corpus(config)
        registry = build_metadata_registry(config, pages)
        chunks: list[ChunkRecord] = chunk_corpus(pages, config)

        tokenizer = getattr(embedder, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("Embedder must expose a .tokenizer for token-aware windowing")

        windows, w_stats = build_retrieval_windows(
            chunks,
            tokenizer=tokenizer,
            target_tokens=config.window_target_tokens,
            max_tokens=config.window_max_tokens,
            overlap_tokens=config.window_overlap_tokens,
            max_embedding_tokens=config.max_embedding_tokens,
        )

        if extract_tables:
            table_windows = extract_table_windows_for_corpus(
                config,
                pages,
                tokenizer=tokenizer,
                max_tokens=config.window_max_tokens,
                max_embedding_tokens=config.max_embedding_tokens,
            )
            metrics.table_windows_count = len(table_windows)
            windows.extend(table_windows)

        metrics.window_stats = w_stats

        # Encode document passages WITHOUT query instruction
        texts = [w.text for w in windows]
        if texts:
            logger.info("Encoding %d retrieval windows (batch_size=%d)...", len(texts), config.embedding_batch_size)
            embeddings = embedder.encode(
                texts,
                batch_size=config.embedding_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            embeddings = np.asarray(embeddings, dtype=np.float32)
        else:
            embeddings = np.zeros((0, 0), dtype=np.float32)

        metrics.index_build_seconds = time.perf_counter() - t_build
        metrics.embedding_shape = (
            (int(embeddings.shape[0]), int(embeddings.shape[1]))
            if embeddings.ndim == 2
            else (0, 0)
        )

        logger.info(
            "Built hybrid index (%d windows, shape=%s) in %.2fs",
            len(windows),
            metrics.embedding_shape,
            metrics.index_build_seconds,
        )

        if use_cache:
            dim = int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.shape[0] > 0 else 0
            manifest = _cache_manifest(config, corpus_fp, len(windows), dim)
            save_index_cache(config.cache_dir, windows, embeddings, manifest)
            metrics.cache_size_bytes = sum(
                (config.cache_dir / f).stat().st_size
                for f in ("embeddings.npy", "windows.jsonl", "metadata.json")
                if (config.cache_dir / f).is_file()
            )

        return cls(windows, embeddings, registry, embedder, config, metrics)

    def _encode_query(self, semantic_query: str) -> np.ndarray:
        """Encode a query WITH the BGE query instruction."""
        prompted = f"{self.config.query_instruction}{semantic_query}"
        vec = self.embedder.encode(
            [prompted],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vec, dtype=np.float32).reshape(-1)

    def _candidate_indices(self, filt: RetrievalFilter | None) -> list[int]:
        if filt is None or filt.is_unrestricted():
            return list(range(len(self.windows)))
        eligible_docs = resolve_eligible_doc_ids(self.registry, filt)
        if not eligible_docs:
            return []
        return [
            i for i, w in enumerate(self.windows) if w.doc_id in eligible_docs
        ]

    def search_dense(
        self,
        question: QuestionRecord | str,
        filt: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """Dense-only retrieval over metadata-filtered candidates."""
        k = top_k if top_k is not None else self.config.final_top_k
        candidates = self._candidate_indices(filt)
        if not candidates or k <= 0:
            return []

        sem_q, _ = build_retrieval_queries(
            question,
            include_context=not (filt and filt.doc_types == {"regulation"}),
        )
        q_vec = self._encode_query(sem_q)
        hits = self.dense_index.search(q_vec, candidates, top_k=k)
        return [
            self._to_passage(
                idx,
                score=score,
                dense_score=score,
                dense_rank=rank,
            )
            for rank, (idx, score) in enumerate(hits, start=1)
        ]

    def search_sparse(
        self,
        question: QuestionRecord | str,
        filt: RetrievalFilter | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """BM25-only retrieval over metadata-filtered candidates."""
        k = top_k if top_k is not None else self.config.final_top_k
        candidates = self._candidate_indices(filt)
        if not candidates or k <= 0:
            return []

        _, lex_q = build_retrieval_queries(
            question,
            include_context=not (filt and filt.doc_types == {"regulation"}),
        )
        hits = self.sparse_index.search(lex_q, candidates, top_k=k)
        return [
            self._to_passage(
                idx,
                score=score,
                sparse_score=score,
                sparse_rank=rank,
            )
            for rank, (idx, score) in enumerate(hits, start=1)
        ]

    def search(
        self,
        question: QuestionRecord | str,
        filt: RetrievalFilter | None = None,
        top_k: int | None = None,
        expand_context: bool = True,
        dense_top_k: int | None = None,
        sparse_top_k: int | None = None,
        rrf_k: int | None = None,
        evidence_token_budget: int | None = None,
    ) -> list[RetrievedPassage]:
        """
        Hybrid retrieval (Dense + BM25 + RRF) with metadata filtering,
        overlap deduplication, and controlled context expansion.
        """
        final_k = top_k if top_k is not None else self.config.final_top_k
        d_k = dense_top_k if dense_top_k is not None else self.config.dense_top_k
        s_k = sparse_top_k if sparse_top_k is not None else self.config.sparse_top_k
        k_rrf = rrf_k if rrf_k is not None else self.config.rrf_k
        budget = (
            evidence_token_budget
            if evidence_token_budget is not None
            else self.config.evidence_token_budget
        )

        candidates = self._candidate_indices(filt)
        if not candidates or final_k <= 0:
            return []

        is_reg_only = bool(filt and filt.doc_types == {"regulation"})
        sem_q, lex_q = build_retrieval_queries(
            question, include_context=not is_reg_only
        )

        q_vec = self._encode_query(sem_q)
        dense_hits = self.dense_index.search(q_vec, candidates, top_k=d_k)
        sparse_hits = self.sparse_index.search(lex_q, candidates, top_k=s_k)

        fused = reciprocal_rank_fusion(
            dense_hits, sparse_hits, k=k_rrf, windows=self.windows
        )

        selected: list[_FusedCandidate] = []
        per_page_counts: dict[tuple[str, int], int] = {}

        for cand in fused:
            win = self.windows[cand.window_idx]
            page_key = (win.pdf_filename, win.page_number)

            if per_page_counts.get(page_key, 0) >= 2:
                continue

            is_dup = False
            for prev_cand in selected:
                prev_win = self.windows[prev_cand.window_idx]
                if prev_win.pdf_filename != win.pdf_filename:
                    continue
                if prev_win.page_number == win.page_number:
                    if prev_win.parent_chunk_id == win.parent_chunk_id:
                        if _token_jaccard(prev_win.text, win.text) > 0.60:
                            is_dup = True
                            break
                    elif _token_jaccard(prev_win.text, win.text) > 0.75:
                        is_dup = True
                        break
            if is_dup:
                continue

            selected.append(cand)
            per_page_counts[page_key] = per_page_counts.get(page_key, 0) + 1

            if len(selected) >= final_k:
                break

        passages: list[RetrievedPassage] = []
        used_tokens = 0
        for cand in selected:
            w = self.windows[cand.window_idx]
            w_toks = w.token_count or len(w.text.split())
            if passages and used_tokens + w_toks > budget:
                break
            passages.append(
                self._to_passage(
                    cand.window_idx,
                    score=cand.rrf_score,
                    dense_score=cand.dense_score,
                    sparse_score=cand.sparse_score,
                    dense_rank=cand.dense_rank,
                    sparse_rank=cand.sparse_rank,
                    rrf_score=cand.rrf_score,
                    expanded=False,
                )
            )
            used_tokens += w_toks

        if expand_context and passages:
            eligible_set = set(candidates)
            expanded_passages: list[RetrievedPassage] = []
            seen_win_ids = {p.window_id for p in passages}

            for p in passages:
                expanded_passages.append(p)
                idx = self._id_to_idx.get(p.window_id)
                if idx is None:
                    continue
                win = self.windows[idx]
                if not _needs_continuation_expansion(win):
                    continue

                neighbor_idx = self._find_continuation_neighbor(idx, eligible_set)
                if neighbor_idx is None:
                    continue
                nw = self.windows[neighbor_idx]
                if nw.window_id in seen_win_ids:
                    continue
                n_toks = nw.token_count or len(nw.text.split())
                if used_tokens + n_toks > budget:
                    continue

                seen_win_ids.add(nw.window_id)
                used_tokens += n_toks
                expanded_passages.append(
                    self._to_passage(
                        neighbor_idx,
                        score=p.rrf_score * 0.99,
                        rrf_score=p.rrf_score,
                        expanded=True,
                    )
                )

            passages = expanded_passages

        return passages

    def _find_continuation_neighbor(
        self, window_idx: int, eligible_set: set[int]
    ) -> int | None:
        """Find the immediate next window on the same page or page+1."""
        win = self.windows[window_idx]
        same_page = self._page_to_indices.get((win.pdf_filename, win.page_number), [])
        for cand_idx in same_page:
            if cand_idx > window_idx and cand_idx in eligible_set:
                if not self.windows[cand_idx].is_table_derived:
                    return cand_idx

        next_page = self._page_to_indices.get(
            (win.pdf_filename, win.page_number + 1), []
        )
        for cand_idx in next_page:
            if cand_idx in eligible_set and not self.windows[cand_idx].is_table_derived:
                return cand_idx

        return None

    def _to_passage(
        self,
        window_idx: int,
        score: float = 0.0,
        dense_score: float = 0.0,
        sparse_score: float = 0.0,
        dense_rank: int | None = None,
        sparse_rank: int | None = None,
        rrf_score: float = 0.0,
        expanded: bool = False,
    ) -> RetrievedPassage:
        w = self.windows[window_idx]
        return RetrievedPassage(
            doc=w.pdf_filename,
            page=w.page_number,
            text=w.raw_text,
            score=score,
            chunk_id=w.parent_chunk_id,
            window_id=w.window_id,
            dense_score=dense_score,
            sparse_score=sparse_score,
            dense_rank=dense_rank,
            sparse_rank=sparse_rank,
            rrf_score=rrf_score,
            expanded=expanded,
        )


# ── Backward-compatible functional helper ───────────────────────────


def retrieve(
    question: QuestionRecord | str,
    chunks: Sequence[ChunkRecord] | None = None,
    top_k: int = 8,
    retriever: HybridRetriever | None = None,
    filt: RetrievalFilter | None = None,
) -> list[RetrievedPassage]:
    """
    Functional wrapper around ``HybridRetriever.search``.
    """
    if retriever is not None:
        return retriever.search(question, filt=filt, top_k=top_k)

    raise ValueError(
        "Pass a HybridRetriever instance (e.g. HybridRetriever.from_corpus(config))."
    )
