"""
Tests for PolicyQA-AI Phase 3: question context extraction, product/edition
resolution, temporal FY boundaries, regulatory applicability, multi-group
retrieval orchestration, and leakage prevention.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.config import AppConfig
from src.resolver import (
    build_retrieval_plan,
    classify_intents,
    extract_question_context,
    filing_fy_interval,
    parse_date_string,
    resolve_editions,
    resolve_products,
    resolve_regulatory_applicability,
    retrieve_with_plan,
)
from src.retriever import HybridRetriever, tokenize_for_bm25
from src.schemas import DocumentMetadata, ExtractedContext, QuestionRecord, RetrievalWindow


# ── Synthetic registry & mock embedder ──────────────────────────────


def _full_corpus_style_registry() -> list[DocumentMetadata]:
    return [
        DocumentMetadata(
            doc_id="care_v1",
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
            doc_id="care_v2",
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
            doc_id="digit_sc",
            pdf_filename="GoDigit_SupremeCare_policy-wording_GODHLGP24055V012324.pdf",
            doc_type="policy",
            insurer="Go Digit General Insurance Ltd.",
            product_name="Digit Supreme Care",
            product_aliases=["Digit Supreme Care", "Supreme Care"],
            uin="GODHLGP24055V012324",
            uin_version=1,
            filing_fy="2023-24",
        ),
        DocumentMetadata(
            doc_id="hdfc_opt",
            pdf_filename="HDFCERGO_myOptimaSecure_policy-wording_HDFHLIP25041V062425.pdf",
            doc_type="policy",
            insurer="HDFC ERGO General Insurance Company Limited",
            product_name="my:health Optima Secure",
            product_aliases=["my:health Optima Secure", "myOptima Secure", "Optima Secure"],
            uin="HDFHLIP25041V062425",
            uin_version=6,
            filing_fy="2024-25",
        ),
        DocumentMetadata(
            doc_id="niva_v1",
            pdf_filename="NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223.pdf",
            doc_type="policy",
            insurer="Niva Bupa Health Insurance Company Limited",
            product_name="ReAssure 2.0",
            product_aliases=["ReAssure 2.0"],
            uin="NBHHLIP23169V012223",
            edition="v1",
            uin_version=1,
            filing_fy="2022-23",
        ),
        DocumentMetadata(
            doc_id="niva_v2",
            pdf_filename="NivaBupa_ReAssure2.0_policy-wording_v2_NBHHLIP26042V022526.pdf",
            doc_type="policy",
            insurer="Niva Bupa Health Insurance Company Limited",
            product_name="ReAssure 2.0",
            product_aliases=["ReAssure 2.0"],
            uin="NBHHLIP26042V022526",
            edition="v2",
            uin_version=2,
            filing_fy="2025-26",
        ),
        DocumentMetadata(
            doc_id="star_assure",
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
            doc_id="star_super",
            pdf_filename="StarHealth_SuperStar_policy-wording_SHAHLIP25036V012425.pdf",
            doc_type="policy",
            insurer="Star Health and Allied Insurance Company Limited",
            product_name="Super Star",
            product_aliases=["Star Health Super Star", "Star Super Star", "Super Star", "SuperStar"],
            uin="SHAHLIP25036V012425",
            uin_version=1,
            filing_fy="2024-25",
        ),
        DocumentMetadata(
            doc_id="reg_gazette",
            pdf_filename="IRDAI_Insurance-Products-Regulations-2024_Gazette.pdf",
            doc_type="regulation",
            regulatory_issue_date="2024-03-22",
            regulatory_effective_date="2024-04-01",
        ),
        DocumentMetadata(
            doc_id="reg_mc",
            pdf_filename="IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
            doc_type="regulation",
            regulatory_issue_date="2024-05-29",
            regulatory_effective_date="2024-05-29",
        ),
    ]


class _MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(w)) % 10000 for w in text.split()]


class _MockEmbedder:
    def __init__(self, dim: int = 32) -> None:
        self.dim = dim
        self.tokenizer = _MockTokenizer()

    def encode(self, sentences, **kwargs):
        if isinstance(sentences, str):
            sentences = [sentences]
        mat = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            for tok in tokenize_for_bm25(s):
                mat[i, sum(ord(c) for c in tok) % self.dim] += 1.0
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (mat / norms).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════
# 1. Product & insurer resolution
# ═══════════════════════════════════════════════════════════════════


class TestProductResolution:
    def test_exact_uin_resolution(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t1",
            "question": "What is the waiting period under UIN CHIHLIP23128V012223?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.product_status == "identified"
        assert plan.edition_status == "confirmed"
        assert plan.resolved_editions[0]["uin"] == "CHIHLIP23128V012223"

    def test_similar_product_names_not_confused(self) -> None:
        reg = _full_corpus_style_registry()

        # Care Supreme vs Digit Supreme Care
        q_care = QuestionRecord.from_dict({"id": "t2", "question": "Does Care Supreme cover air ambulance?"})
        p_care = build_retrieval_plan(q_care, reg)
        assert p_care.resolved_products == ["Care Health Insurance Limited|Care Supreme"]

        q_digit = QuestionRecord.from_dict({"id": "t3", "question": "What is covered in Digit Supreme Care?"})
        p_digit = build_retrieval_plan(q_digit, reg)
        assert p_digit.resolved_products == ["Go Digit General Insurance Ltd.|Digit Supreme Care"]

        # Star Health Assure vs Niva Bupa ReAssure 2.0 vs Star Super Star
        q_niva = QuestionRecord.from_dict({"id": "t4", "question": "How does ReAssure 2.0 Booster+ work?"})
        p_niva = build_retrieval_plan(q_niva, reg)
        assert p_niva.resolved_products == ["Niva Bupa Health Insurance Company Limited|ReAssure 2.0"]

        q_super = QuestionRecord.from_dict({"id": "t5", "question": "What are the benefits of Star Super Star?"})
        p_super = build_retrieval_plan(q_super, reg)
        assert p_super.resolved_products == ["Star Health and Allied Insurance Company Limited|Super Star"]

    def test_product_aliases_compact_spacing(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({"id": "t6", "question": "Does myOptimaSecure cover consumables?"})
        plan = build_retrieval_plan(q, reg)
        assert plan.product_status == "identified"
        assert "HDFC ERGO General Insurance Company Limited|my:health Optima Secure" in plan.resolved_products

    def test_insurer_only_question_is_ambiguous(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({"id": "t7", "question": "What is the room rent limit in Star Health policies?"})
        plan = build_retrieval_plan(q, reg)
        assert plan.product_status == "ambiguous"
        assert len(plan.resolved_products) == 2

    def test_unknown_or_absent_product_not_substituted(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t8",
            "question": "What is covered under HDFC ERGO Optima Restore?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.product_status == "absent_from_corpus"
        assert plan.resolved_products == []
        assert plan.retrieval_groups == []


# ═══════════════════════════════════════════════════════════════════
# 2. Context extraction, contradictions & temporal edition logic
# ═══════════════════════════════════════════════════════════════════


class TestEditionAndTemporalReasoning:
    def test_conflicting_customer_context_detected(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t9",
            "question": "What is covered under Care Supreme v2?",
            "product": "Care Supreme",
            "edition": "v1",
        })
        plan = build_retrieval_plan(q, reg)
        assert any("conflicts" in u.lower() for u in plan.uncertainties)

    def test_explicit_edition_selection(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t10",
            "question": "What is the deductible under Care Supreme v1?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.edition_status == "confirmed"
        assert len(plan.resolved_editions) == 1
        assert plan.resolved_editions[0]["edition"] == "v1"

    def test_fy_interval_boundaries(self) -> None:
        assert filing_fy_interval("2022-23") == (date(2022, 4, 1), date(2023, 3, 31))
        assert filing_fy_interval("2024-25") == (date(2024, 4, 1), date(2025, 3, 31))
        assert filing_fy_interval("2025-26") == (date(2025, 4, 1), date(2026, 3, 31))

    def test_date_before_newer_edition_fy_selects_older(self) -> None:
        reg = _full_corpus_style_registry()
        care_docs = [m for m in reg if m.product_name == "Care Supreme"]
        ctx = ExtractedContext(last_renewal_date="2024-03-31")  # 1 day before FY 2024-25
        status, docs, _, _, _ = resolve_editions(care_docs, ctx, intents=["policy_specific"])
        assert status == "inferred"
        assert len(docs) == 1
        assert docs[0].edition == "v1"

    def test_date_inside_newer_edition_fy_retains_both(self) -> None:
        reg = _full_corpus_style_registry()
        care_docs = [m for m in reg if m.product_name == "Care Supreme"]
        ctx = ExtractedContext(last_renewal_date="2024-08-15")  # inside FY 2024-25
        status, docs, _, _, uncert = resolve_editions(care_docs, ctx, intents=["policy_specific"])
        assert status == "uncertain"
        assert len(docs) == 2
        assert len(uncert) >= 1

    def test_date_after_newer_edition_fy_infers_newer(self) -> None:
        reg = _full_corpus_style_registry()
        care_docs = [m for m in reg if m.product_name == "Care Supreme"]
        ctx = ExtractedContext(last_renewal_date="2025-06-01")  # after FY 2024-25
        status, docs, _, assump, _ = resolve_editions(care_docs, ctx, intents=["policy_specific"])
        assert status == "inferred"
        assert len(docs) == 1
        assert docs[0].edition == "v2"
        assert len(assump) >= 1

    def test_missing_renewal_date_does_not_infer_annual_renewal(self) -> None:
        reg = _full_corpus_style_registry()
        niva_docs = [m for m in reg if m.product_name == "ReAssure 2.0"]
        # Purchased in 2023, no renewal date, no renewal frequency -> must NOT assume 2026 renewal
        ctx = ExtractedContext(purchase_date="2023-05-10")
        status, docs, _, _, uncert = resolve_editions(niva_docs, ctx, intents=["policy_specific"])
        assert status == "inferred"
        assert docs[0].edition == "v1"
        assert any("annual renewals are not inferred" in u.lower() for u in uncert)

    def test_explicit_multi_year_tenure(self) -> None:
        reg = _full_corpus_style_registry()
        niva_docs = [m for m in reg if m.product_name == "ReAssure 2.0"]
        q = QuestionRecord.from_dict({
            "id": "t11",
            "question": "I bought a 3-year policy of Niva Bupa ReAssure 2.0 on 15 January 2025. What applies?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.extracted_context.policy_tenure_years == 3
        assert plan.resolved_editions[0]["edition"] == "v1"


# ═══════════════════════════════════════════════════════════════════
# 3. Regulatory applicability & precedence
# ═══════════════════════════════════════════════════════════════════


class TestRegulatoryApplicability:
    def test_general_regulatory_question(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t12",
            "question": "What is the IRDAI deadline for cashless pre-authorisation?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.regulatory_status == "general_regulatory_question"
        assert "general_regulation" in plan.intents
        assert all(g.doc_type == "regulation" for g in plan.retrieval_groups)

    def test_renewal_before_regulation(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t13",
            "question": "My Star Health Assure policy was last renewed on 2024-05-01. What is the free look period?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.regulatory_status == "not_applicable"

    def test_renewal_after_regulation(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t14",
            "question": "My Star Health Assure policy was last renewed on 2024-09-10. How fast must cashless be approved?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.regulatory_status == "applicable"

    def test_regulation_effective_date_boundary_cashless(self) -> None:
        reg = _full_corpus_style_registry()
        # Cashless threshold is 2024-07-31: renewal on 2024-07-30 -> not_applicable, 2024-07-31 -> applicable
        q_before = QuestionRecord.from_dict({
            "id": "t15a",
            "question": "Under Care Supreme v1 renewed on 2024-07-30, how fast is cashless approval?",
        })
        q_on = QuestionRecord.from_dict({
            "id": "t15b",
            "question": "Under Care Supreme v1 renewed on 2024-07-31, how fast is cashless approval?",
        })
        assert build_retrieval_plan(q_before, reg).regulatory_status == "not_applicable"
        assert build_retrieval_plan(q_on, reg).regulatory_status == "applicable"

    def test_uncertain_regulation_when_renewal_missing(self) -> None:
        reg = _full_corpus_style_registry()
        q = QuestionRecord.from_dict({
            "id": "t16",
            "question": "I bought Care Supreme v1 on 2023-01-10. What is my free look cancellation period?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.regulatory_status == "uncertain"
        assert any(g.doc_type == "regulation" for g in plan.retrieval_groups)
        assert any(g.doc_type == "policy" for g in plan.retrieval_groups)


# ═══════════════════════════════════════════════════════════════════
# 4. Multi-group retrieval, budget & contamination prevention
# ═══════════════════════════════════════════════════════════════════


class TestMultiGroupRetrieval:
    def _make_retriever(self) -> HybridRetriever:
        reg = _full_corpus_style_registry()
        wins = [
            RetrievalWindow("w_c1", "c1", "care_v1", reg[0].pdf_filename, 12, 0, "Care Supreme v1 smart select room rent", "Care Supreme v1 smart select room rent", token_count=10),
            RetrievalWindow("w_c2", "c2", "care_v2", reg[1].pdf_filename, 14, 0, "Care Supreme v2 smart select room rent", "Care Supreme v2 smart select room rent", token_count=10),
            RetrievalWindow("w_n1", "n1", "niva_v1", reg[4].pdf_filename, 9, 0, "ReAssure 2.0 v1 Safeguard or Safeguard+ choose one", "ReAssure 2.0 v1 Safeguard or Safeguard+ choose one", token_count=12),
            RetrievalWindow("w_n2", "n2", "niva_v2", reg[5].pdf_filename, 16, 0, "ReAssure 2.0 v2 Safeguard or Safeguard+ choose one", "ReAssure 2.0 v2 Safeguard or Safeguard+ choose one", token_count=12),
            RetrievalWindow("w_sa", "sa1", "star_assure", reg[6].pdf_filename, 6, 0, "Star Health Assure 5 lakh sum insured room rent 1%", "Star Health Assure 5 lakh sum insured room rent 1%", token_count=12),
            RetrievalWindow("w_ss", "ss1", "star_super", reg[7].pdf_filename, 16, 0, "Star Super Star room rent modification Single Private AC", "Star Super Star room rent modification Single Private AC", token_count=12),
            RetrievalWindow("w_mc", "mc1", "reg_mc", reg[9].pdf_filename, 9, 0, "IRDAI Master Circular cashless authorisation within 1 hour", "IRDAI Master Circular cashless authorisation within 1 hour", token_count=12),
        ]
        emb = _MockEmbedder()
        embs = emb.encode([w.text for w in wins])
        return HybridRetriever(wins, embs, reg, emb)

    def test_multiple_edition_retrieval_keeps_both(self) -> None:
        ret = self._make_retriever()
        q = QuestionRecord.from_dict({
            "id": "t17",
            "question": "Can I take both Safeguard and Safeguard+ on my Niva Bupa ReAssure 2.0 policy?",
        })
        passages, plan, trace = retrieve_with_plan(q, ret)
        docs = {p.doc for p in passages}
        assert "NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223.pdf" in docs
        assert "NivaBupa_ReAssure2.0_policy-wording_v2_NBHHLIP26042V022526.pdf" in docs
        assert trace.id == "t17"
        assert trace.selected_editions is not None and len(trace.selected_editions) == 2

    def test_multiple_product_comparison_retrieval(self) -> None:
        ret = self._make_retriever()
        q = QuestionRecord.from_dict({
            "id": "t18",
            "question": "Compare room rent between Star Health Assure and Care Supreme v1.",
        })
        passages, plan, _ = retrieve_with_plan(q, ret)
        assert "product_comparison" in plan.intents
        docs = {p.doc for p in passages}
        assert "StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf" in docs
        assert "CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf" in docs

    def test_prevents_wrong_product_contamination(self) -> None:
        ret = self._make_retriever()
        q = QuestionRecord.from_dict({
            "id": "t19",
            "question": "My Star Super Star policy has Room Rent Modification. What rooms are allowed?",
        })
        passages, _, _ = retrieve_with_plan(q, ret)
        assert len(passages) >= 1
        assert all("SuperStar" in p.doc for p in passages)

    def test_leakage_prevention_and_exact_source_metadata(self) -> None:
        ret = self._make_retriever()
        q = QuestionRecord.from_dict({
            "id": "t20",
            "question": "What room rent is allowed in Star Health Assure?",
            "answer": "SECRET_LEAK_TEXT",
            "sources": [{"doc": "FakeDoc.pdf", "page": 999}],
        })
        passages, plan, trace = retrieve_with_plan(q, ret)
        assert "SECRET_LEAK_TEXT" not in plan.original_question
        assert all(p.doc.endswith(".pdf") and p.page >= 1 for p in passages)
        assert all(p.doc != "FakeDoc.pdf" for p in passages)
        assert "passages" in trace.to_dict()


# ═══════════════════════════════════════════════════════════════════
# 5. Corpus integration test (uses real .cache/)
# ═══════════════════════════════════════════════════════════════════

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
SKIP_CORPUS = not (CORPUS_DIR / "pdf").is_dir()


@pytest.mark.skipif(SKIP_CORPUS, reason="corpus not available")
class TestPhase3CorpusIntegration:
    def test_plan_and_retrieve_on_real_corpus(self) -> None:
        cfg = AppConfig(corpus_dir=CORPUS_DIR)
        ret = HybridRetriever.from_corpus(cfg, use_cache=True)
        q = QuestionRecord.from_dict({
            "id": "syn_01",
            "question": "I renewed my Care Supreme v2 policy in June 2025. What is the cashless approval timeline?",
        })
        passages, plan, trace = retrieve_with_plan(q, ret, cfg)
        assert plan.product_status == "identified"
        assert plan.regulatory_status == "applicable"
        assert len(passages) >= 2
        docs = {p.doc for p in passages}
        assert "CareHealth_CareSupreme_policy-wording_v2_CHIHLIP25047V022425.pdf" in docs
        assert any(d.startswith("IRDAI_") for d in docs)
        assert trace.timing_ms is not None and trace.timing_ms > 0
