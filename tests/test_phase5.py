"""
Phase 5 regression tests: citation anchoring removal, extractive evidence
focusing, table header preservation, multi-edition separation, status-answer
consistency, prohibition contradiction, and HTTP attempt counting.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
import requests

from src.llm import OllamaClient
from src.prompts import (
    EvidenceItem,
    _trim_evidence_preserving_groups,
    build_evidence_items,
    build_qa_prompt,
    focus_evidence_text,
)
from src.resolver import build_retrieval_plan
from src.schemas import DocumentMetadata, QuestionRecord, RetrievedPassage
from src.validator import validate_llm_response


def _sample_reg() -> list[DocumentMetadata]:
    return [
        DocumentMetadata(
            doc_id="n1",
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
            doc_id="n2",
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
    ]


class TestPhase5PromptAndFocusing:
    def test_citation_anchoring_removed_from_prompt(self) -> None:
        reg = _sample_reg()
        q = QuestionRecord.from_dict({"id": "r1", "question": "What is ReAssure 2.0?"})
        plan = build_retrieval_plan(q, reg)
        passages = [
            RetrievedPassage(doc=reg[0].pdf_filename, page=1, text="ReAssure 2.0 covers allopathy.", retrieval_group="policy_0_v1"),
        ]
        ev = build_evidence_items(passages, plan, reg)
        _, user_prompt = build_qa_prompt(q, plan, ev)
        fmt_section = user_prompt.split("RESPONSE FORMAT")[-1]
        assert '"E1"' not in fmt_section
        assert "[]" not in fmt_section

    def test_table_header_preserved_in_focus(self) -> None:
        table_text = (
            "[Structured Table | Test.pdf p.6]\n"
            "| Sum Insured (Rs.) | 500000 | 1000000 |\n"
            "| Dental Limit | 5000 | 10000 |\n"
            + "\n".join(f"| Extra Row {i} | 100 | 200 |" for i in range(40))
            + "\n| Room Rent Criteria | 1% per day | Any Room |"
        )
        focused = focus_evidence_text(table_text, "What is the room rent criteria for 500000?", max_chars=400)
        assert "| Sum Insured (Rs.) | 500000 | 1000000 |" in focused
        assert "| Room Rent Criteria | 1% per day | Any Room |" in focused

    def test_focus_preserves_neighboring_conditions(self) -> None:
        lines = [f"Unrelated clause {i}: general policy terms and definitions apply." for i in range(30)]
        lines[15] = "15) Free Look Period:"
        lines[16] = "You have 30 days from receipt of policy document to cancel."
        lines[17] = "Applicable only for policies with a term of one year or more."
        raw = "\n".join(lines)
        focused = focus_evidence_text(raw, "How long is the free look period to cancel?", max_chars=450)
        assert "30 days from receipt" in focused
        assert "one year or more" in focused

    def test_multi_edition_separation_and_trimming_preserves_groups(self) -> None:
        reg = _sample_reg()
        q = QuestionRecord.from_dict({"id": "r2", "question": "Compare ReAssure 2.0 v1 and v2."})
        plan = build_retrieval_plan(q, reg)
        items = [
            EvidenceItem("E1", reg[0].pdf_filename, 9, "policy", "v1", "A" * 200, uin=reg[0].uin, raw_text="A" * 200, retrieval_group="policy_0_v1"),
            EvidenceItem("E2", reg[0].pdf_filename, 10, "policy", "v1", "B" * 200, uin=reg[0].uin, raw_text="B" * 200, retrieval_group="policy_0_v1"),
            EvidenceItem("E3", reg[1].pdf_filename, 16, "policy", "v2", "C" * 200, uin=reg[1].uin, raw_text="C" * 200, retrieval_group="policy_1_v2"),
        ]
        trimmed = _trim_evidence_preserving_groups(items, max_chars=750)
        groups_kept = {it.retrieval_group for it in trimmed}
        assert groups_kept == {"policy_0_v1", "policy_1_v2"}

        _, user_prompt = build_qa_prompt(q, plan, items)
        assert "Multiple editions retrieved" in user_prompt
        assert "edition=v1" in user_prompt and "edition=v2" in user_prompt


class TestPhase5ValidationAndLLMTracking:
    def _ev(self) -> list[EvidenceItem]:
        return [
            EvidenceItem("E1", "NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223.pdf", 9, "policy", "v1", "You can choose either Safeguard or Safeguard+ at a given point in time, not both.", uin="NBHHLIP23169V012223", raw_text="You can choose either Safeguard or Safeguard+ at a given point in time, not both.", retrieval_group="policy_0_v1"),
            EvidenceItem("E2", "NivaBupa_ReAssure2.0_policy-wording_v2_NBHHLIP26042V022526.pdf", 16, "policy", "v2", "Choose either Safeguard or Safeguard+.", uin="NBHHLIP26042V022526", raw_text="Choose either Safeguard or Safeguard+.", retrieval_group="policy_1_v2"),
        ]

    def test_status_answer_inconsistency_rejected(self) -> None:
        ev = self._ev()
        raw = json.dumps({
            "status": "answered",
            "answer": "The best ratio is not definitively known from the provided evidence.",
            "evidence_ids": ["E1"],
        })
        res = validate_llm_response(raw, ev)
        assert not res.is_valid
        assert any("contradicts status='answered'" in e for e in res.errors)

    def test_speculation_in_insufficient_evidence_rejected(self) -> None:
        ev = self._ev()
        raw = json.dumps({
            "status": "insufficient_evidence",
            "answer": "Not known. However, based on general rules, insurers usually pay.",
            "evidence_ids": [],
        })
        res = validate_llm_response(raw, ev)
        assert not res.is_valid
        assert any("speculative" in e.lower() for e in res.errors)

    def test_prohibition_contradiction_rejected(self) -> None:
        ev = self._ev()
        raw = json.dumps({
            "status": "answered",
            "answer": "Yes, you can take both Safeguard and Safeguard+ together.",
            "evidence_ids": ["E1"],
        })
        res = validate_llm_response(raw, ev)
        assert not res.is_valid
        assert any("prohibition" in e.lower() for e in res.errors)

    def test_comparison_missing_group_emits_warning(self) -> None:
        reg = _sample_reg()
        q = QuestionRecord.from_dict({"id": "r3", "question": "Compare Safeguard in ReAssure 2.0 v1 and v2."})
        plan = build_retrieval_plan(q, reg)
        ev = self._ev()
        raw = json.dumps({
            "status": "answered",
            "answer": "In v1, you choose either Safeguard or Safeguard+.",
            "evidence_ids": ["E1"],
        })
        res = validate_llm_response(raw, ev, plan=plan)
        assert res.is_valid
        assert any("cited only group" in w.lower() for w in res.warnings)

    def test_http_attempts_counted_on_fallback(self) -> None:
        mock_sess = MagicMock(spec=requests.Session)
        r400 = MagicMock(status_code=400, text="schema unsupported")
        r200 = MagicMock(status_code=200)
        r200.json.return_value = {
            "model": "gemma3:1b",
            "message": {"content": '{"status":"answered","answer":"ok","evidence_ids":[]}'},
        }
        mock_sess.post.side_effect = [r400, r200]
        client = OllamaClient(model="gemma3:1b", session=mock_sess)
        resp = client.chat("sys", "usr", response_schema={"type": "object"})
        assert resp.used_fallback_format is True
        assert resp.http_attempts == 2

    def test_table_column_value_pairs_serialized(self) -> None:
        tbl = (
            "| Sum Insured in lakhs | 5 | 10/15/20/25 |\n"
            "| Room Rent Criteria | Up to 1% per day | Any Room (Except suite) |"
        )
        focused = focus_evidence_text(tbl, "room rent for 15 lakhs")
        assert "[Table Column-Value Pairs]" in focused
        assert "5: Up to 1% per day" in focused
        assert "10/15/20/25: Any Room (Except suite)" in focused
