"""
Tests for PolicyQA-AI Phase 2: token-aware retrieval windows, dense/BM25/RRF
retrieval, metadata filtering, deduplication, context expansion, and caching.

Fast unit tests use synthetic fixtures and deterministic mock embeddings.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.chunking import build_retrieval_windows
from src.config import AppConfig
from src.retriever import (
    DenseIndex,
    HybridRetriever,
    RetrievalFilter,
    SparseIndex,
    build_retrieval_queries,
    compute_corpus_fingerprint,
    load_index_cache,
    reciprocal_rank_fusion,
    resolve_eligible_doc_ids,
    save_index_cache,
    tokenize_for_bm25,
)
from src.schemas import (
    ChunkRecord,
    DocumentMetadata,
    QuestionRecord,
    RetrievalWindow,
    _stable_id,
)


# ── Mock tokenizer & embedder for fast deterministic unit tests ─────


class _WordMockTokenizer:
    """Simple whitespace tokenizer that mimics HF encode/decode."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(w)) % 10000 for w in text.split()]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{t}" for t in token_ids)


class _DeterministicMockEmbedder:
    """
    Deterministic bag-of-words hashed embedder (dim=32, normalized float32).
    Allows semantic-like overlap testing without downloading weights.
    """

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.tokenizer = _WordMockTokenizer()

    def encode(
        self,
        sentences: list[str] | str,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        if isinstance(sentences, str):
            sentences = [sentences]
        mat = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for row_i, s in enumerate(sentences):
            for tok in tokenize_for_bm25(s):
                bucket = sum(ord(c) for c in tok) % self.dim
                mat[row_i, bucket] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            mat = mat / norms
        return mat.astype(np.float32)


def _make_sample_registry() -> list[DocumentMetadata]:
    return [
        DocumentMetadata(
            doc_id="doc_care_v1",
            pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
            doc_type="policy",
            insurer="Care Health Insurance Limited",
            product_name="Care Supreme",
            product_aliases=["Care Supreme"],
            uin="CHIHLIP23128V012223",
            edition="v1",
            uin_version=1,
            filing_fy="2022-23",
        ),
        DocumentMetadata(
            doc_id="doc_care_v2",
            pdf_filename="CareHealth_CareSupreme_policy-wording_v2_CHIHLIP25047V022425.pdf",
            doc_type="policy",
            insurer="Care Health Insurance Limited",
            product_name="Care Supreme",
            product_aliases=["Care Supreme"],
            uin="CHIHLIP25047V022425",
            edition="v2",
            uin_version=2,
            filing_fy="2024-25",
        ),
        DocumentMetadata(
            doc_id="doc_star",
            pdf_filename="StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf",
            doc_type="policy",
            insurer="Star Health and Allied Insurance Company Limited",
            product_name="Star Health Assure Insurance Policy",
            product_aliases=["Star Health Assure", "Star Assure"],
            uin="SHAHLIP23131V022223",
            uin_version=2,
            filing_fy="2022-23",
        ),
        DocumentMetadata(
            doc_id="doc_reg",
            pdf_filename="IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
            doc_type="regulation",
            regulatory_issue_date="2024-05-29",
        ),
    ]


def _make_sample_windows() -> list[RetrievalWindow]:
    return [
        RetrievalWindow(
            window_id="w_care_v1_p10",
            parent_chunk_id="c_care_v1_p10",
            doc_id="doc_care_v1",
            pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
            page_number=10,
            window_index=0,
            text="Room rent is covered up to Single Private AC Room under Care Supreme v1",
            raw_text="Room rent is covered up to Single Private AC Room under Care Supreme v1",
            token_count=14,
        ),
        RetrievalWindow(
            window_id="w_care_v1_p11",
            parent_chunk_id="c_care_v1_p11",
            doc_id="doc_care_v1",
            pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
            page_number=11,
            window_index=0,
            text="Continuation of room rent conditions: ICU charges are covered at actuals.",
            raw_text="Continuation of room rent conditions: ICU charges are covered at actuals.",
            token_count=12,
        ),
        RetrievalWindow(
            window_id="w_care_v2_p12",
            parent_chunk_id="c_care_v2_p12",
            doc_id="doc_care_v2",
            pdf_filename="CareHealth_CareSupreme_policy-wording_v2_CHIHLIP25047V022425.pdf",
            page_number=12,
            window_index=0,
            text="Pre-existing diseases Code- Excl01 have a 36 months waiting period in v2.",
            raw_text="Pre-existing diseases Code- Excl01 have a 36 months waiting period in v2.",
            token_count=13,
        ),
        RetrievalWindow(
            window_id="w_star_p6",
            parent_chunk_id="c_star_p6",
            doc_id="doc_star",
            pdf_filename="StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf",
            page_number=6,
            window_index=0,
            text="With a 5 lakh sum insured, room rent is covered up to 1% of sum insured per day.",
            raw_text="With a 5 lakh sum insured, room rent is covered up to 1% of sum insured per day.",
            token_count=18,
        ),
        RetrievalWindow(
            window_id="w_reg_p9",
            parent_chunk_id="c_reg_p9",
            doc_id="doc_reg",
            pdf_filename="IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
            page_number=9,
            window_index=0,
            text="The insurer shall decide on cashless authorisation request within 1 hour of receipt.",
            raw_text="The insurer shall decide on cashless authorisation request within 1 hour of receipt.",
            token_count=14,
        ),
    ]


# ═══════════════════════════════════════════════════════════════════
# 1. Token-aware splitting & embedding length
# ═══════════════════════════════════════════════════════════════════


class TestTokenAwareWindows:
    def test_oversized_chunk_split_within_limit(self) -> None:
        sentences = [
            f"Clause {i}: The insured person is entitled to hospitalisation benefits up to 50% of sum insured."
            for i in range(40)
        ]
        long_text = " ".join(sentences)
        chunk = ChunkRecord(
            chunk_id="chunk_big",
            doc_id="doc1",
            pdf_filename="TestPolicy.pdf",
            page_number=5,
            chunk_index=0,
            text=long_text,
            raw_text=long_text,
            section_heading="3.1 Benefits",
        )
        tok = _WordMockTokenizer()
        windows, stats = build_retrieval_windows(
            [chunk],
            tokenizer=tok,
            target_tokens=80,
            max_tokens=100,
            overlap_tokens=15,
            max_embedding_tokens=110,
            special_tokens=4,
        )
        assert stats.original_chunks == 1
        assert stats.oversized_chunks == 1
        assert len(windows) > 1
        for w in windows:
            assert w.token_count + 4 <= 110
            assert w.parent_chunk_id == "chunk_big"
            assert w.pdf_filename == "TestPolicy.pdf"
            assert w.page_number == 5

    def test_small_chunk_not_split(self) -> None:
        chunk = ChunkRecord(
            chunk_id="chunk_small",
            doc_id="doc1",
            pdf_filename="TestPolicy.pdf",
            page_number=2,
            chunk_index=0,
            text="Short clause about AYUSH treatment.",
            raw_text="Short clause about AYUSH treatment.",
        )
        tok = _WordMockTokenizer()
        windows, stats = build_retrieval_windows([chunk], tokenizer=tok)
        assert stats.oversized_chunks == 0
        assert len(windows) == 1
        assert windows[0].parent_chunk_id == "chunk_small"
        assert windows[0].window_id == _stable_id("chunk_small", "0", "txt")


# ═══════════════════════════════════════════════════════════════════
# 2. BM25 tokenization & ranking
# ═══════════════════════════════════════════════════════════════════


class TestBM25:
    def test_preserves_insurance_tokens(self) -> None:
        text = "Section 3.1.2: Code- Excl01, 20% co-payment, ₹5,00,000, UIN CHIHLIP23128V012223, 30-day wait"
        tokens = tokenize_for_bm25(text)
        assert "3.1.2" in tokens
        assert "excl01" in tokens
        assert "20%" in tokens
        assert "500000" in tokens
        assert "chihlip23128v012223" in tokens
        assert "co-payment" in tokens
        assert "30-day" in tokens

    def test_sparse_excludes_zero_scores(self) -> None:
        windows = _make_sample_windows()
        sparse = SparseIndex(windows)
        hits = sparse.search("cashless authorisation hour", list(range(len(windows))), top_k=5)
        assert len(hits) >= 1
        assert hits[0][0] == 4  # w_reg_p9
        for _, score in hits:
            assert score > 0.0


# ═══════════════════════════════════════════════════════════════════
# 3. Dense ranking, RRF formula & deterministic ordering
# ═══════════════════════════════════════════════════════════════════


class TestDenseAndRRF:
    def test_dense_tie_breaking_deterministic(self) -> None:
        emb = np.array(
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        )
        idx = DenseIndex(emb)
        q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        hits = idx.search(q, [0, 1, 2], top_k=3)
        assert hits[0][0] == 0
        assert hits[1][0] == 1
        assert hits[0][1] == pytest.approx(1.0)

    def test_rrf_formula_exact(self) -> None:
        dense = [(0, 0.9), (1, 0.8)]
        sparse = [(1, 12.0), (2, 8.0)]
        fused = reciprocal_rank_fusion(dense, sparse, k=60)
        by_idx = {c.window_idx: c for c in fused}

        # Candidate 1 is rank 2 in dense, rank 1 in sparse
        expected_1 = 1.0 / (60 + 2) + 1.0 / (60 + 1)
        assert by_idx[1].rrf_score == pytest.approx(expected_1)
        assert by_idx[1].dense_rank == 2
        assert by_idx[1].sparse_rank == 1

        # Candidate 0 is only in dense (rank 1)
        assert by_idx[0].rrf_score == pytest.approx(1.0 / 61)
        assert by_idx[0].sparse_rank is None

        # Candidate 2 is only in sparse (rank 2)
        assert by_idx[2].rrf_score == pytest.approx(1.0 / 62)
        assert by_idx[2].dense_rank is None

        # Top fused result must be candidate 1
        assert fused[0].window_idx == 1


# ═══════════════════════════════════════════════════════════════════
# 4. Metadata filtering, policy-only, regulation-only, empty sets
# ═══════════════════════════════════════════════════════════════════


class TestMetadataFiltering:
    def _build_retriever(self) -> HybridRetriever:
        reg = _make_sample_registry()
        wins = _make_sample_windows()
        emb_model = _DeterministicMockEmbedder()
        embs = emb_model.encode([w.text for w in wins])
        return HybridRetriever(wins, embs, reg, emb_model)

    def test_policy_only_and_regulation_only(self) -> None:
        ret = self._build_retriever()

        reg_hits = ret.search(
            "cashless room rent",
            filt=RetrievalFilter(doc_types={"regulation"}),
            top_k=5,
            expand_context=False,
        )
        assert len(reg_hits) == 1
        assert reg_hits[0].doc.startswith("IRDAI_")

        pol_hits = ret.search(
            "room rent",
            filt=RetrievalFilter(doc_types={"policy"}),
            top_k=5,
            expand_context=False,
        )
        assert all(not p.doc.startswith("IRDAI_") for p in pol_hits)

    def test_edition_filter_before_topk(self) -> None:
        ret = self._build_retriever()
        hits_v2 = ret.search(
            "Care Supreme waiting period room rent",
            filt=RetrievalFilter(products={"Care Supreme"}, editions={"v2"}),
            top_k=5,
            expand_context=False,
        )
        assert len(hits_v2) == 1
        assert "v2_" in hits_v2[0].doc

    def test_empty_candidate_set_graceful(self) -> None:
        ret = self._build_retriever()
        hits = ret.search(
            "room rent",
            filt=RetrievalFilter(products={"NonExistentProduct"}),
            top_k=5,
        )
        assert hits == []
        assert ret.search_dense("room rent", filt=RetrievalFilter(products={"None"})) == []
        assert ret.search_sparse("room rent", filt=RetrievalFilter(products={"None"})) == []


# ═══════════════════════════════════════════════════════════════════
# 5. Deduplication, context expansion & leakage prevention
# ═══════════════════════════════════════════════════════════════════


class TestExpansionDedupAndLeakage:
    def test_deduplication_overlapping_windows_same_chunk(self) -> None:
        reg = _make_sample_registry()[:1]
        wins = [
            RetrievalWindow(
                window_id="w1",
                parent_chunk_id="c1",
                doc_id="doc_care_v1",
                pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
                page_number=10,
                window_index=0,
                text="Room rent is covered up to Single Private AC Room in Care Supreme.",
                raw_text="Room rent is covered up to Single Private AC Room in Care Supreme.",
                token_count=14,
            ),
            RetrievalWindow(
                window_id="w2",
                parent_chunk_id="c1",
                doc_id="doc_care_v1",
                pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
                page_number=10,
                window_index=1,
                text="Room rent is covered up to Single Private AC Room in Care Supreme policy.",
                raw_text="Room rent is covered up to Single Private AC Room in Care Supreme policy.",
                token_count=15,
            ),
        ]
        emb_model = _DeterministicMockEmbedder()
        embs = emb_model.encode([w.text for w in wins])
        ret = HybridRetriever(wins, embs, reg, emb_model)
        hits = ret.search("Room rent Single Private AC Room", top_k=5, expand_context=False)
        assert len(hits) == 1

    def test_context_expansion_preserves_page_number(self) -> None:
        reg = _make_sample_registry()[:1]
        wins = [
            RetrievalWindow(
                window_id="w0",
                parent_chunk_id="c0",
                doc_id="doc_care_v1",
                pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
                page_number=2,
                window_index=0,
                text="General preamble definitions of the insurance contract.",
                raw_text="General preamble definitions of the insurance contract.",
                token_count=8,
            ),
            RetrievalWindow(
                window_id="w1",
                parent_chunk_id="c1",
                doc_id="doc_care_v1",
                pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
                page_number=10,
                window_index=0,
                # Ends without period -> triggers continuation expansion
                text="Room rent is covered up to Single Private AC Room and",
                raw_text="Room rent is covered up to Single Private AC Room and",
                token_count=12,
            ),
            RetrievalWindow(
                window_id="w2",
                parent_chunk_id="c2",
                doc_id="doc_care_v1",
                pdf_filename="CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf",
                page_number=11,
                window_index=0,
                text="ICU charges are covered at actuals without sub-limit.",
                raw_text="ICU charges are covered at actuals without sub-limit.",
                token_count=10,
            ),
        ]
        emb_model = _DeterministicMockEmbedder()
        embs = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.5]], dtype=np.float32)
        # Ensure query encodes to [1.0, 0.0]
        class _ExactEmbedder:
            tokenizer = _WordMockTokenizer()
            def encode(self, sentences, **kwargs):
                return np.array([[1.0, 0.0] for _ in sentences], dtype=np.float32)

        ret = HybridRetriever(wins, embs, reg, _ExactEmbedder())
        hits = ret.search("Single Private AC Room", top_k=1, expand_context=True)
        assert len(hits) == 2
        assert hits[0].page == 10 and hits[0].expanded is False
        assert hits[1].page == 11 and hits[1].expanded is True

    def test_query_construction_never_leaks_answer(self) -> None:
        q = QuestionRecord.from_dict(
            {
                "id": "p01",
                "question": "What kind of hospital room am I allowed?",
                "product": "Star Health Assure",
                "answer": "SECRET_REFERENCE_ANSWER_12345",
                "sources": [{"doc": "StarHealth_Assure.pdf", "page": 6}],
            }
        )
        sem_q, lex_q = build_retrieval_queries(q)
        assert "SECRET_REFERENCE_ANSWER_12345" not in sem_q
        assert "SECRET_REFERENCE_ANSWER_12345" not in lex_q
        assert "Star Health Assure" in lex_q


# ═══════════════════════════════════════════════════════════════════
# 6. Cache creation, invalidation & corrupted cache recovery
# ═══════════════════════════════════════════════════════════════════


class TestIndexCache:
    def test_cache_save_load_invalidation_and_corruption(self, tmp_path: Path) -> None:
        corpus_dir = tmp_path / "corpus"
        (corpus_dir / "pdf").mkdir(parents=True)
        (corpus_dir / "text").mkdir(parents=True)
        (corpus_dir / "pdf" / "DocA.pdf").write_bytes(b"%PDF-1.4")
        (corpus_dir / "text" / "DocA.txt").write_text("--- page 1 ---\nHello policy.", encoding="utf-8")

        cache_dir = tmp_path / ".cache"
        cfg = AppConfig(corpus_dir=corpus_dir, cache_dir=cache_dir)
        fp = compute_corpus_fingerprint(cfg)
        wins = _make_sample_windows()[:2]
        embs = np.ones((2, 8), dtype=np.float32)

        from src.retriever import _cache_manifest
        manifest = _cache_manifest(cfg, fp, len(wins), 8)
        save_index_cache(cache_dir, wins, embs, manifest)

        loaded = load_index_cache(cache_dir, cfg, fp)
        assert loaded is not None
        assert len(loaded[0]) == 2
        assert loaded[1].shape == (2, 8)

        # Invalidation when corpus text changes
        (corpus_dir / "text" / "DocA.txt").write_text("--- page 1 ---\nChanged policy.", encoding="utf-8")
        new_fp = compute_corpus_fingerprint(cfg)
        assert load_index_cache(cache_dir, cfg, new_fp) is None

        # Invalidation when model config changes
        cfg_diff = AppConfig(corpus_dir=corpus_dir, cache_dir=cache_dir, embedding_model="other-model")
        assert load_index_cache(cache_dir, cfg_diff, fp) is None

        # Corrupted cache recovery
        (cache_dir / "metadata.json").write_text("{corrupt json", encoding="utf-8")
        assert load_index_cache(cache_dir, cfg, fp) is None


# ═══════════════════════════════════════════════════════════════════
# 7. Real corpus integration test (uses BAAI/bge-small-en-v1.5)
# ═══════════════════════════════════════════════════════════════════

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
SKIP_CORPUS = not (CORPUS_DIR / "pdf").is_dir()


@pytest.mark.skipif(SKIP_CORPUS, reason="corpus not available")
class TestPhase2CorpusIntegration:
    def test_real_corpus_hybrid_retrieval(self) -> None:
        cfg = AppConfig(corpus_dir=CORPUS_DIR)
        ret = HybridRetriever.from_corpus(cfg, use_cache=True, extract_tables=True)
        assert len(ret.windows) > 1200

        # Ensure all windows fit embedding max token length
        for w in ret.windows:
            assert w.token_count + 4 <= cfg.max_embedding_tokens

        hits = ret.search("free look period cancel policy", top_k=5)
        assert len(hits) >= 1
        for h in hits:
            assert h.doc.endswith(".pdf")
            assert h.page >= 1
            assert len(h.text.strip()) > 0
