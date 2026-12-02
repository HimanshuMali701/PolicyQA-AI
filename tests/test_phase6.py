"""
Phase 6 regression tests: layout-aware merged-row table extraction,
adaptive two-stage prompting, Stage 1 quotation/grounding validation,
and abstention/comparison consistency.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

from src.chunking import _format_table_rows
from src.config import AppConfig
from src.llm import LLMResponse, OllamaClient
from src.pipeline import process_single_question
from src.prompts import (
    EvidenceItem,
    _serialize_pipe_table_pairs,
    build_stage2_prompt,
    should_use_two_stage,
)
from src.resolver import build_retrieval_plan
from src.retriever import HybridRetriever
from src.schemas import DocumentMetadata, QuestionRecord, RetrievedPassage
from src.validator import validate_stage1_extraction


def _sample_reg() -> list[DocumentMetadata]:
    return [
        DocumentMetadata(
            doc_id="a1",
            pdf_filename="InsurerA_PlanX_v1_INSHLIP23001V012223.pdf",
            doc_type="policy",
            insurer="Insurer A",
            product_name="Plan X",
            product_aliases=["Plan X"],
            uin="INSHLIP23001V012223",
            edition="v1",
            uin_version=1,
            filing_fy="2022-23",
        ),
        DocumentMetadata(
            doc_id="a2",
            pdf_filename="InsurerA_PlanX_v2_INSHLIP25002V022425.pdf",
            doc_type="policy",
            insurer="Insurer A",
            product_name="Plan X",
            product_aliases=["Plan X"],
            uin="INSHLIP25002V022425",
            edition="v2",
            uin_version=2,
            filing_fy="2024-25",
        ),
        DocumentMetadata(
            doc_id="reg1",
            pdf_filename="IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
            doc_type="regulation",
            insurer="IRDAI",
            regulatory_issue_date="2024-05-29",
            regulatory_effective_date="2024-05-29",
        ),
    ]


class TestPhase6TableAndRouting:
    def test_merged_continuation_rows_and_ligatures(self) -> None:
        raw_rows = [
            ["SL", "Cover", "Options", "Opt-in", "Opt-out"],
            ["1", "Room Modi\ufb01cation", "Single AC", "Both", "1st renewal only"],
            ["", "", "Shared Room", "", ""],
            ["", "", "General Ward", "", ""],
        ]
        lines = _format_table_rows(raw_rows)
        assert len(lines) == 2
        assert "Room Modification" in lines[1]
        assert "Single AC / Shared Room / General Ward" in lines[1]

        pairs = _serialize_pipe_table_pairs(lines)
        assert "Options: Single AC / Shared Room / General Ward" in pairs
        assert "Opt-out: 1st renewal only" in pairs

    def test_adaptive_two_stage_routing(self) -> None:
        reg = _sample_reg()
        q_simple = QuestionRecord.from_dict({"id": "s1", "question": "What is the cashless turnaround time?"})
        plan_simple = build_retrieval_plan(q_simple, reg)
        ev_simple = [EvidenceItem("E1", reg[2].pdf_filename, 9, "regulation", None, "Within one hour.")]
        assert should_use_two_stage(q_simple, plan_simple, ev_simple) is False

        q_tbl = QuestionRecord.from_dict({"id": "s2", "question": "What is the limit for 5 lakh sum insured?"})
        ev_tbl = [EvidenceItem("E1", reg[0].pdf_filename, 6, "policy", "v1", "| SI | 5 |\n| Room | 1% |", is_table_derived=True)]
        assert should_use_two_stage(q_tbl, plan_simple, ev_tbl) is True

        q_comp = QuestionRecord.from_dict({"id": "s3", "question": "Compare Plan X v1 and v2."})
        plan_comp = build_retrieval_plan(q_comp, reg)
        assert should_use_two_stage(q_comp, plan_comp, ev_simple) is True


class TestPhase6ValidationAndTwoStagePipeline:
    def test_stage1_rejects_ungrounded_quotes_and_unknown_ids(self) -> None:
        ev = [
            EvidenceItem(
                "E1",
                "InsurerA_PlanX_v1_INSHLIP23001V012223.pdf",
                6,
                "policy",
                "v1",
                "For Sum Insured 5 lakh, room rent is up to 1% of Sum Insured per day.",
                raw_text="For Sum Insured 5 lakh, room rent is up to 1% of Sum Insured per day.",
            )
        ]
        raw = json.dumps({
            "sufficient_evidence": True,
            "missing_information": "",
            "extracted_facts": [
                {
                    "evidence_id": "E1",
                    "quote": "room rent is up to 1% of Sum Insured per day",
                    "fact": "5 lakh sum insured has 1% per day room rent.",
                    "conditions_and_exceptions": "Applies to 5 lakh sum insured.",
                },
                {
                    "evidence_id": "E1",
                    "quote": "completely fabricated sentence about dental implants",
                    "fact": "Dental implants are covered.",
                    "conditions_and_exceptions": "",
                },
                {
                    "evidence_id": "E99",
                    "quote": "room rent",
                    "fact": "Bad ID.",
                    "conditions_and_exceptions": "",
                },
            ],
        })
        res = validate_stage1_extraction(raw, ev, "room rent for 5 lakh")
        assert res.is_valid is True
        assert len(res.validated_facts) == 1
        assert len(res.rejected_facts) == 2
        assert res.validated_facts[0]["evidence_id"] == "E1"

    def test_stage2_prompt_contains_only_validated_excerpts(self) -> None:
        reg = _sample_reg()
        q = QuestionRecord.from_dict({"id": "t1", "question": "Compare Plan X v1 and v2."})
        plan = build_retrieval_plan(q, reg)
        ev_map = {
            "E1": EvidenceItem("E1", reg[0].pdf_filename, 5, "policy", "v1", "v1 allows A only.", retrieval_group="policy_0_v1"),
            "E2": EvidenceItem("E2", reg[1].pdf_filename, 8, "policy", "v2", "v2 allows A and B.", retrieval_group="policy_1_v2"),
            "E3": EvidenceItem("E3", reg[0].pdf_filename, 20, "policy", "v1", "Unrelated noise.", retrieval_group="policy_0_v1"),
        }
        v_facts = [
            {"evidence_id": "E1", "quote": "v1 allows A only", "fact": "v1 allows A only.", "conditions_and_exceptions": "Not B"},
            {"evidence_id": "E2", "quote": "v2 allows A and B", "fact": "v2 allows both.", "conditions_and_exceptions": "None"},
        ]
        _, user_prompt = build_stage2_prompt(q, plan, v_facts, ev_map)
        assert "v1 allows A only" in user_prompt
        assert "v2 allows A and B" in user_prompt
        assert "Unrelated noise" not in user_prompt

    def test_two_stage_abstention_short_circuit(self, monkeypatch) -> None:
        reg = _sample_reg()
        q = QuestionRecord.from_dict({"id": "t2", "question": "Which insurer has the highest claim ratio?"})
        plan = build_retrieval_plan(q, reg)
        passages = [
            RetrievedPassage(doc=reg[2].pdf_filename, page=13, text="Insurers should strive for faster settlement.", retrieval_group="reg_0")
        ]
        monkeypatch.setattr(
            "src.pipeline.retrieve_with_plan",
            lambda question, retriever, cfg, expand_context=False: (passages, plan, MagicMock(passages=[], model_name="")),
        )
        mock_ret = MagicMock(spec=HybridRetriever)
        mock_ret.registry = reg
        mock_llm = MagicMock(spec=OllamaClient)
        mock_llm.model = "gemma3:4b"
        mock_llm.chat.return_value = LLMResponse(
            content=json.dumps({
                "sufficient_evidence": False,
                "missing_information": "No insurer-specific claim ratio statistics exist in the corpus.",
                "extracted_facts": [],
            }),
            model="gemma3:4b",
            latency_ms=10.0,
            http_attempts=1,
        )
        ans, _, calls = process_single_question(q, mock_ret, mock_llm, AppConfig(enable_two_stage=True))
        assert calls == 1
        assert ans.status == "insufficient_evidence"
        assert ans.citations == []
        assert "claim ratio" in ans.answer.lower()

    def test_sum_insured_column_matching_and_adaptive_budget(self) -> None:
        from src.prompts import _adaptive_evidence_char_budget, build_qa_prompt

        tbl = (
            "| Sum Insured in lakhs (Rs.) | 5 | 10/15/20/25 |\n"
            "| Room Rent Criteria | Up to 1% of Sum Insured per day | Any Room (Except suite or above category) |"
        )
        pairs = _serialize_pipe_table_pairs(tbl.splitlines(), sum_insured="15 lakh")
        assert "[Matched Sum Insured (10/15/20/25): Any Room (Except suite or above category)]" in pairs

        reg = _sample_reg()
        q_simple = QuestionRecord.from_dict({"id": "b1", "question": "What is the cashless turnaround time?"})
        plan_simple = build_retrieval_plan(q_simple, reg)
        ev_simple = [EvidenceItem("E1", reg[2].pdf_filename, 9, "regulation", None, "Within one hour.", retrieval_group="reg_0")]
        assert _adaptive_evidence_char_budget(plan_simple, ev_simple) == 3600

        q_multi = QuestionRecord.from_dict({"id": "b2", "question": "Compare Plan X v1 and v2."})
        plan_multi = build_retrieval_plan(q_multi, reg)
        assert _adaptive_evidence_char_budget(plan_multi, ev_simple) == 7200
