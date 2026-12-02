"""
Tests for PolicyQA-AI Phase 4: Ollama client, prompt & evidence builder,
citation validation, repair & abstention, pipeline orchestration, CLI,
and Phase 3 temporal precision regressions.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests

import run as cli_run
from src.config import AppConfig
from src.llm import (
    LLMConnectionError,
    LLMHTTPError,
    LLMMalformedResponseError,
    LLMModelNotFoundError,
    LLMResponse,
    LLMTimeoutError,
    OllamaClient,
    normalize_ollama_base_url,
)
from src.pipeline import run_pipeline
from src.prompts import EvidenceItem, RESPONSE_JSON_SCHEMA, build_qa_prompt
from src.resolver import build_retrieval_plan, parse_date_with_precision
from src.retriever import HybridRetriever, tokenize_for_bm25
from src.schemas import DocumentMetadata, QuestionRecord, RetrievalWindow
from src.validator import parse_llm_json, validate_llm_response


# ── Helpers & mocks ─────────────────────────────────────────────────


def _sample_evidence() -> list[EvidenceItem]:
    return [
        EvidenceItem(
            evidence_id="E1",
            doc="StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf",
            page=6,
            doc_type="policy",
            edition=None,
            text="For Sum Insured Rs. 5,00,000, Room Rent is up to 1% of Sum Insured per day (Rs. 5,000).",
            retrieval_group="policy_0_v2",
        ),
        EvidenceItem(
            evidence_id="E2",
            doc="StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf",
            page=6,
            doc_type="policy",
            edition=None,
            text="ICU charges are covered at actuals.",
            retrieval_group="policy_0_v2",
        ),
        EvidenceItem(
            evidence_id="E3",
            doc="IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
            page=9,
            doc_type="regulation",
            edition=None,
            text="Insurer shall decide on cashless authorisation within 1 hour of receipt.",
            retrieval_group="regulation",
            applicability_status="applicable",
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


def _mini_retriever() -> HybridRetriever:
    reg = [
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
            doc_id="reg_mc",
            pdf_filename="IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf",
            doc_type="regulation",
            regulatory_issue_date="2024-05-29",
            regulatory_effective_date="2024-05-29",
        ),
    ]
    wins = [
        RetrievalWindow(
            "w1", "c1", "star_assure", reg[0].pdf_filename, 6, 0,
            "Star Health Assure 5 lakh sum insured room rent 1% per day Rs. 5,000",
            "Star Health Assure 5 lakh sum insured room rent 1% per day Rs. 5,000",
            token_count=14,
        ),
        RetrievalWindow(
            "w2", "c2", "reg_mc", reg[1].pdf_filename, 9, 0,
            "IRDAI Master Circular cashless authorisation within 1 hour ₹5,000",
            "IRDAI Master Circular cashless authorisation within 1 hour ₹5,000",
            token_count=12,
        ),
    ]
    emb = _MockEmbedder()
    return HybridRetriever(wins, emb.encode([w.text for w in wins]), reg, emb)


# ═══════════════════════════════════════════════════════════════════
# 1. Phase 3 Temporal Precision Regressions
# ═══════════════════════════════════════════════════════════════════


class TestTemporalPrecisionRegressions:
    def test_month_and_year_precision_parsed(self) -> None:
        m_res = parse_date_with_precision("May 2024")
        assert m_res is not None
        assert m_res[2] == "month"
        assert m_res[0].isoformat() == "2024-05-01"
        assert m_res[1].isoformat() == "2024-05-31"

        y_res = parse_date_with_precision("2024")
        assert y_res is not None
        assert y_res[2] == "year"
        assert y_res[0].isoformat() == "2024-01-01"
        assert y_res[1].isoformat() == "2024-12-31"

    def test_month_spanning_reg_effective_date_is_uncertain(self) -> None:
        reg = _mini_retriever().registry
        # May 2024 spans 2024-05-29 Master Circular effective date -> must be uncertain
        q = QuestionRecord.from_dict({
            "id": "tp1",
            "question": "My Star Health Assure policy was renewed in May 2024. What is the free look rule?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.regulatory_status == "uncertain"
        assert any("month precision" in u.lower() for u in plan.uncertainties)

    def test_corpus_only_distinguished_from_confirmed_edition(self) -> None:
        reg = _mini_retriever().registry
        q = QuestionRecord.from_dict({
            "id": "tp2",
            "question": "What room rent applies in Star Health Assure?",
        })
        plan = build_retrieval_plan(q, reg)
        assert plan.edition_status == "corpus_only"


# ═══════════════════════════════════════════════════════════════════
# 2. OllamaClient & Environment Configuration
# ═══════════════════════════════════════════════════════════════════


class TestOllamaClient:
    def test_env_var_config_and_url_normalization(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1/")
        monkeypatch.setenv("LLM_MODEL", "gemma3:1b")
        cfg = AppConfig()
        client = OllamaClient.from_config(cfg)
        assert client.base_url == "http://localhost:11434"
        assert client.model == "gemma3:1b"
        assert normalize_ollama_base_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434"

    def test_request_construction_and_success(self) -> None:
        mock_sess = MagicMock(spec=requests.Session)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "model": "gemma3:1b",
            "message": {"role": "assistant", "content": '{"status":"answered","answer":"1%","evidence_ids":["E1"]}'},
            "prompt_eval_count": 120,
            "eval_count": 20,
        }
        mock_sess.post.return_value = mock_resp

        client = OllamaClient(base_url="http://localhost:11434/", model="gemma3:1b", session=mock_sess)
        res = client.chat("sys", "usr", response_schema=RESPONSE_JSON_SCHEMA)

        assert res.content.startswith("{")
        assert res.prompt_eval_count == 120
        assert res.eval_count == 20
        call_args = mock_sess.post.call_args
        assert call_args[0][0] == "http://localhost:11434/api/chat"
        payload = call_args[1]["json"]
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == 0.0
        assert payload["format"] == RESPONSE_JSON_SCHEMA

    def test_error_handling_connection_timeout_http_missing_model_malformed(self) -> None:
        mock_sess = MagicMock(spec=requests.Session)
        client = OllamaClient(model="gemma3:1b", session=mock_sess)

        mock_sess.post.side_effect = requests.exceptions.ConnectionError("refused")
        with pytest.raises(LLMConnectionError):
            client.chat("s", "u")

        mock_sess.post.side_effect = requests.exceptions.Timeout("timed out")
        with pytest.raises(LLMTimeoutError):
            client.chat("s", "u")

        mock_sess.post.side_effect = None
        r404 = MagicMock(status_code=404, text="model not found")
        mock_sess.post.return_value = r404
        with pytest.raises(LLMModelNotFoundError):
            client.chat("s", "u")

        r500 = MagicMock(status_code=500, text="internal server error")
        mock_sess.post.return_value = r500
        with pytest.raises(LLMHTTPError):
            client.chat("s", "u")

        r_bad = MagicMock(status_code=200, text="not json")
        r_bad.json.side_effect = ValueError("bad json")
        mock_sess.post.return_value = r_bad
        with pytest.raises(LLMMalformedResponseError):
            client.chat("s", "u")


# ═══════════════════════════════════════════════════════════════════
# 3. Citation Validation & JSON Recovery
# ═══════════════════════════════════════════════════════════════════


class TestCitationValidation:
    def test_valid_structured_response_and_deduplication(self) -> None:
        ev = _sample_evidence()
        # E1 and E2 are both on page 6 of StarHealth Assure -> should deduplicate to 1 citation
        raw = json.dumps({
            "status": "answered",
            "answer": "Room rent is up to 1% of Sum Insured per day (Rs. 5,000).",
            "evidence_ids": ["E1", "E2"],
        })
        res = validate_llm_response(raw, ev)
        assert res.is_valid
        assert res.status == "answered"
        assert len(res.citations) == 1
        assert res.citations[0].doc == "StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf"
        assert res.citations[0].page == 6

    def test_markdown_fenced_json_recovery(self) -> None:
        ev = _sample_evidence()
        raw = 'Here is the answer:\n```json\n{"status": "conditional", "answer": "Depends on renewal date.", "evidence_ids": ["E3"]}\n```'
        parsed = parse_llm_json(raw)
        assert parsed is not None
        res = validate_llm_response(raw, ev)
        assert res.is_valid
        assert res.status == "conditional"
        assert res.citations[0].page == 9

    def test_invalid_json_missing_fields_invalid_ids_and_empty_evidence(self) -> None:
        ev = _sample_evidence()

        assert not validate_llm_response("not json at all", ev).is_valid
        assert not validate_llm_response('{"status":"answered"}', ev).is_valid
        assert not validate_llm_response('{"status":"bad","answer":"hi","evidence_ids":["E1"]}', ev).is_valid
        assert not validate_llm_response('{"status":"answered","answer":"hi","evidence_ids":["E99"]}', ev).is_valid
        assert not validate_llm_response('{"status":"answered","answer":"hi","evidence_ids":[]}', ev).is_valid

    def test_insufficient_evidence_allows_empty_citations(self) -> None:
        ev = _sample_evidence()
        raw = '{"status":"insufficient_evidence","answer":"The supplied documents do not establish this.","evidence_ids":[]}'
        res = validate_llm_response(raw, ev)
        assert res.is_valid
        assert res.citations == []


# ═══════════════════════════════════════════════════════════════════
# 4. Pipeline Repair, Error Isolation, Ordering, UTF-8 & CLI
# ═══════════════════════════════════════════════════════════════════


class TestPipelineAndCLI:
    def test_single_corrective_retry_and_failure_after_repair(self, tmp_path: Path) -> None:
        ret = _mini_retriever()
        qfile = tmp_path / "questions.jsonl"
        qfile.write_text(
            json.dumps({"id": "q1", "question": "What room rent applies in Star Health Assure?"}) + "\n"
            + json.dumps({"id": "q2", "question": "What is the cashless timeline?"}) + "\n",
            encoding="utf-8",
        )
        out_file = tmp_path / "answers.jsonl"
        trace_file = tmp_path / "trace.jsonl"

        mock_llm = MagicMock(spec=OllamaClient)
        mock_llm.model = "gemma3:1b"
        mock_llm.base_url = "http://localhost:11434"
        # q1: bad E99 first, then repaired to E1; q2: bad JSON twice -> safe fallback
        mock_llm.chat.side_effect = [
            LLMResponse('{"status":"answered","answer":"1%","evidence_ids":["E99"]}', "gemma3:1b", 10.0),
            LLMResponse('{"status":"answered","answer":"1% of sum insured (₹5,000).","evidence_ids":["E1"]}', "gemma3:1b", 10.0),
            LLMResponse("bad json 1", "gemma3:1b", 10.0),
            LLMResponse("bad json 2", "gemma3:1b", 10.0),
        ]

        cfg = AppConfig(questions_path=qfile, output_path=out_file, trace_path=trace_file)
        summary = run_pipeline(cfg, retriever=ret, llm_client=mock_llm)

        assert summary.total_questions == 2
        assert summary.total_model_calls == 4  # 2 calls for q1 + 2 calls for q2
        ans_lines = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines()]
        assert [a["id"] for a in ans_lines] == ["q1", "q2"]
        assert "₹5,000" in ans_lines[0]["answer"]
        assert ans_lines[0]["citations"] == [{"doc": "StarHealth_Assure_policy-wording_SHAHLIP23131V022223.pdf", "page": 6}]
        assert ans_lines[1]["citations"] == []
        assert ans_lines[1]["status"] == "insufficient_evidence"

    def test_question_level_exception_does_not_stop_batch(self, tmp_path: Path) -> None:
        ret = _mini_retriever()
        qfile = tmp_path / "questions.jsonl"
        qfile.write_text(
            json.dumps({
                "id": "q1",
                "question": "Cashless timeline?",
                "answer": "SECRET_REF_ANSWER",
                "sources": [{"doc": "Fake.pdf", "page": 1}],
            }) + "\n"
            + json.dumps({"id": "q2", "question": "Star Health Assure room rent?"}) + "\n",
            encoding="utf-8",
        )
        out_file = tmp_path / "answers.jsonl"
        trace_file = tmp_path / "trace.jsonl"

        mock_llm = MagicMock(spec=OllamaClient)
        mock_llm.model = "gemma3:1b"
        mock_llm.base_url = "http://localhost:11434"
        mock_llm.chat.side_effect = [
            LLMConnectionError("connection dropped"),
            LLMResponse('{"status":"answered","answer":"1% of sum insured.","evidence_ids":["E1"]}', "gemma3:1b", 10.0),
        ]

        cfg = AppConfig(questions_path=qfile, output_path=out_file, trace_path=trace_file)
        summary = run_pipeline(cfg, retriever=ret, llm_client=mock_llm)

        assert summary.failed == 1
        assert summary.succeeded == 1
        ans_lines = [json.loads(l) for l in out_file.read_text(encoding="utf-8").splitlines()]
        assert [a["id"] for a in ans_lines] == ["q1", "q2"]
        assert "SECRET_REF_ANSWER" not in trace_file.read_text(encoding="utf-8")

    def test_cli_invocation_with_mocked_pipeline(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        corpus_dir = tmp_path / "corpus"
        corpus_dir.mkdir()
        qfile = tmp_path / "q.jsonl"
        qfile.write_text('{"id":"x1","question":"Hi?"}\n', encoding="utf-8")

        called_cfg = {}

        def _fake_run(cfg: AppConfig):
            called_cfg["cfg"] = cfg
            from src.pipeline import PipelineSummary
            return PipelineSummary(total_questions=1, succeeded=1)

        monkeypatch.setattr(cli_run, "run_pipeline", _fake_run)
        rc = cli_run.main([
            "--corpus", str(corpus_dir),
            "--questions", str(qfile),
            "--out", str(tmp_path / "out.jsonl"),
            "--trace", str(tmp_path / "tr.jsonl"),
        ])
        assert rc == 0
        assert called_cfg["cfg"].questions_path == qfile
