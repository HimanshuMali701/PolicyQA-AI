"""
Tests for PolicyQA-AI Phase 1: ingestion, metadata, chunking, schemas.

Uses small synthetic fixtures where possible, with selective corpus
tests that run only when the corpus is available.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import textwrap
from pathlib import Path

import pytest

# ── Import modules under test ────────────────────────────────────────

from src.config import AppConfig, PAGE_MARKER_PATTERN, REFERENCE_DATE
from src.schemas import (
    ChunkRecord,
    DocumentMetadata,
    PageRecord,
    QuestionRecord,
    AnswerRecord,
    TraceRecord,
    Citation,
    RetrievedPassage,
    _stable_id,
)
from src.ingestion import (
    preprocess,
    split_into_pages,
    txt_to_pdf_filename,
    pdf_to_txt_filename,
    ingest_corpus,
    load_questions,
)
from src.metadata import (
    parse_uin,
    extract_uin_from_filename,
    extract_edition_from_filename,
    build_metadata_registry,
    group_by_product,
)
from src.chunking import chunk_page, chunk_corpus


# ── Synthetic fixtures ──────────────────────────────────────────────

SAMPLE_TXT = textwrap.dedent("""\
    --- page 1 ---
    Welcome to the Policy Document

    --- page 2 ---
    1. Preamble
    This is the preamble text of the policy.
    The insurer is Test Health Insurance Limited.
    UIN: TSTHLIP23001V012223

    2. Definitions
    2.1. Accident means a sudden unforeseen event.
    2.2. Hospital means a clinical establishment.

    --- page 3 ---
    3. Benefits
    3.1. Hospitalization Cover
    The policy covers hospitalization expenses up to Rs. 5,00,000.
    Room rent is limited to 1% of sum insured per day.
    Pre-hospitalization expenses for 30 days are covered.
    Post-hospitalization expenses for 60 days are covered.
    AYUSH treatment is covered up to Rs. 25,000 per policy year.

    3.2. Optional Benefits
    3.2.1. Maternity Cover - available as an add-on.
    3.2.2. Critical Illness - covers 15 listed conditions.

    --- page 4 ---
    4. Exclusions
    4.1. Pre-Existing Diseases: Code- Excl01
    Waiting period of 48 months for pre-existing diseases.
    4.2. Named Ailment Waiting Period: Code- Excl02
    Certain conditions have a 24-month waiting period.
    4.3. 30-day waiting period: Code- Excl03
    No claim within 30 days except for accidents.

    --- page 5 ---
""")

SAMPLE_TXT_WITH_BOM = "\ufeff" + SAMPLE_TXT


@pytest.fixture
def sample_txt_path(tmp_path: Path) -> Path:
    """Write sample TXT to a temp file and return its path."""
    p = tmp_path / "TestDoc_TSTHLIP23001V012223.txt"
    p.write_text(SAMPLE_TXT, encoding="utf-8")
    return p


@pytest.fixture
def sample_corpus(tmp_path: Path) -> Path:
    """Create a minimal corpus directory structure."""
    pdf_dir = tmp_path / "corpus" / "pdf"
    text_dir = tmp_path / "corpus" / "text"
    pdf_dir.mkdir(parents=True)
    text_dir.mkdir(parents=True)

    # Create a dummy PDF (we just need the file to exist for filename matching)
    # We can't easily create a real PDF without dependencies, so we create a
    # minimal one-page file
    dummy_pdf = pdf_dir / "TestDoc_v1_TSTHLIP23001V012223.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.0\nminimal")  # won't pass PyMuPDF validation

    # Create matching text file
    txt_file = text_dir / "TestDoc_v1_TSTHLIP23001V012223.txt"
    txt_file.write_text(SAMPLE_TXT, encoding="utf-8")

    return tmp_path / "corpus"


# ═══════════════════════════════════════════════════════════════════
# 1. UTF-8 / BOM handling
# ═══════════════════════════════════════════════════════════════════


class TestUTF8Handling:
    def test_read_plain_utf8(self, sample_txt_path: Path) -> None:
        text = sample_txt_path.read_text(encoding="utf-8-sig")
        assert "--- page 1 ---" in text

    def test_read_utf8_with_bom(self, tmp_path: Path) -> None:
        p = tmp_path / "bom_test.txt"
        p.write_text(SAMPLE_TXT_WITH_BOM, encoding="utf-8")
        text = p.read_text(encoding="utf-8-sig")
        # BOM should be stripped
        assert text.startswith("--- page 1 ---")

    def test_rupee_symbol_preserved(self) -> None:
        text = "Premium: ₹5,000 per year"
        result = preprocess(text)
        assert "₹5,000" in result

    def test_hindi_characters_preserved(self) -> None:
        text = "बीमा उत्पाद जिजियम 2024"
        result = preprocess(text)
        assert "बीमा" in result


# ═══════════════════════════════════════════════════════════════════
# 2. Page-marker parsing
# ═══════════════════════════════════════════════════════════════════


class TestPageMarkerParsing:
    def test_standard_markers(self) -> None:
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        assert len(pages) == 5
        assert pages[0][0] == 1
        assert pages[-1][0] == 5

    def test_page_numbers_are_sequential(self) -> None:
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        nums = [p[0] for p in pages]
        assert nums == [1, 2, 3, 4, 5]

    def test_page_text_content(self) -> None:
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        # Page 2 should contain the preamble
        assert "Preamble" in pages[1][1]
        assert "TSTHLIP23001V012223" in pages[1][1]

    def test_no_markers_fallback(self) -> None:
        """Text without markers → treated as single page."""
        text = "This is a document without page markers."
        pages = split_into_pages(text, "test.pdf")
        assert len(pages) == 1
        assert pages[0][0] == 1

    def test_marker_regex_pattern(self) -> None:
        pattern = re.compile(PAGE_MARKER_PATTERN, re.MULTILINE)
        assert pattern.match("--- page 1 ---")
        assert pattern.match("--- page 42 ---")
        assert pattern.match("--- page 100 ---")
        assert not pattern.match("-- page 1 --")
        assert not pattern.match("--- page ---")

    def test_empty_page_produces_no_text(self) -> None:
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        # Page 5 is empty (just the marker)
        page5_text = pages[4][1]
        assert page5_text.strip() == ""


# ═══════════════════════════════════════════════════════════════════
# 3. Physical page numbering
# ═══════════════════════════════════════════════════════════════════


class TestPageNumbering:
    def test_page_numbers_match_markers(self) -> None:
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        for page_num, _ in pages:
            assert page_num >= 1

    def test_page_record_preserves_number(self) -> None:
        record = PageRecord(
            page_id="abc123",
            doc_id="doc1",
            pdf_filename="test.pdf",
            page_number=7,
            raw_text="hello",
            clean_text="hello",
        )
        assert record.page_number == 7
        assert record.pdf_filename == "test.pdf"


# ═══════════════════════════════════════════════════════════════════
# 4. TXT ↔ PDF filename mapping
# ═══════════════════════════════════════════════════════════════════


class TestFilenameMapping:
    def test_txt_to_pdf(self) -> None:
        assert (
            txt_to_pdf_filename("CareHealth_CareSupreme_v1_CHIHLIP23128V012223.txt")
            == "CareHealth_CareSupreme_v1_CHIHLIP23128V012223.pdf"
        )

    def test_pdf_to_txt(self) -> None:
        assert (
            pdf_to_txt_filename("NivaBupa_ReAssure2.0_v1_NBHHLIP23169V012223.pdf")
            == "NivaBupa_ReAssure2.0_v1_NBHHLIP23169V012223.txt"
        )

    def test_roundtrip(self) -> None:
        original = "StarHealth_Assure_SHAHLIP23131V022223.pdf"
        txt = pdf_to_txt_filename(original)
        pdf = txt_to_pdf_filename(txt)
        assert pdf == original

    def test_preserves_special_chars(self) -> None:
        """Filenames with dots and special chars are preserved."""
        txt = pdf_to_txt_filename("NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223.pdf")
        assert txt == "NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223.txt"


# ═══════════════════════════════════════════════════════════════════
# 5. Empty-page handling
# ═══════════════════════════════════════════════════════════════════


class TestEmptyPages:
    def test_empty_pages_skipped_in_ingestion(self) -> None:
        """Empty pages should not produce PageRecords."""
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        # Page 5 is empty
        records = []
        for page_num, raw_text in pages:
            clean = preprocess(raw_text)
            if clean:
                records.append(
                    PageRecord(
                        page_id=_stable_id("test.pdf", str(page_num)),
                        doc_id="test",
                        pdf_filename="test.pdf",
                        page_number=page_num,
                        raw_text=raw_text,
                        clean_text=clean,
                    )
                )
        # Should have 4 non-empty pages (pages 1-4)
        assert len(records) == 4
        page_nums = [r.page_number for r in records]
        assert 5 not in page_nums

    def test_empty_page_numbering_preserved(self) -> None:
        """Empty pages don't shift other page numbers."""
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        nums = [p[0] for p in pages]
        assert nums == [1, 2, 3, 4, 5]


# ═══════════════════════════════════════════════════════════════════
# 6. UIN parsing
# ═══════════════════════════════════════════════════════════════════


class TestUINParsing:
    def test_parse_valid_uin(self) -> None:
        parsed = parse_uin("CHIHLIP23128V012223")
        assert parsed is not None
        assert parsed.company_code == "CHI"
        assert parsed.product_type == "HLIP"
        assert parsed.version == 1
        assert parsed.filing_fy == "2022-23"
        assert parsed.fy_start == 2022
        assert parsed.fy_end == 2023

    def test_parse_v2_uin(self) -> None:
        parsed = parse_uin("CHIHLIP25047V022425")
        assert parsed is not None
        assert parsed.version == 2
        assert parsed.filing_fy == "2024-25"

    def test_parse_group_policy_uin(self) -> None:
        parsed = parse_uin("GODHLGP24055V012324")
        assert parsed is not None
        assert parsed.product_type == "HLGP"
        assert parsed.version == 1
        assert parsed.filing_fy == "2023-24"

    def test_parse_v6_uin(self) -> None:
        """HDFC ERGO has version 6."""
        parsed = parse_uin("HDFHLIP25041V062425")
        assert parsed is not None
        assert parsed.version == 6
        assert parsed.filing_fy == "2024-25"

    def test_extract_from_filename(self) -> None:
        uin = extract_uin_from_filename(
            "CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223.pdf"
        )
        assert uin == "CHIHLIP23128V012223"

    def test_extract_from_filename_no_uin(self) -> None:
        uin = extract_uin_from_filename("IRDAI_Master-Circular.pdf")
        assert uin is None

    def test_parse_invalid_uin(self) -> None:
        assert parse_uin("not-a-uin") is None
        assert parse_uin("SHORT") is None

    def test_all_corpus_uins(self) -> None:
        """Verify all UINs from the corpus can be parsed."""
        corpus_uins = [
            "CHIHLIP23128V012223",
            "CHIHLIP25047V022425",
            "GODHLGP24055V012324",
            "HDFHLIP25041V062425",
            "NBHHLIP23169V012223",
            "NBHHLIP26042V022526",
            "SHAHLIP23131V022223",
            "SHAHLIP25036V012425",
        ]
        for uin in corpus_uins:
            parsed = parse_uin(uin)
            assert parsed is not None, f"Failed to parse {uin}"
            assert parsed.version >= 1
            assert len(parsed.filing_fy) == 7  # e.g. "2022-23"


# ═══════════════════════════════════════════════════════════════════
# 7. Multiple policy editions
# ═══════════════════════════════════════════════════════════════════


class TestEditionGroups:
    def test_edition_extraction(self) -> None:
        assert extract_edition_from_filename("policy_v1_UIN.pdf") == "v1"
        assert extract_edition_from_filename("policy_v2_UIN.pdf") == "v2"
        assert extract_edition_from_filename("policy_UIN.pdf") is None

    def test_product_grouping(self) -> None:
        """Products with multiple editions group correctly."""
        m1 = DocumentMetadata(
            doc_id="a",
            pdf_filename="CareHealth_v1.pdf",
            insurer="Care Health",
            product_name="Care Supreme",
            edition="v1",
        )
        m2 = DocumentMetadata(
            doc_id="b",
            pdf_filename="CareHealth_v2.pdf",
            insurer="Care Health",
            product_name="Care Supreme",
            edition="v2",
        )
        m3 = DocumentMetadata(
            doc_id="c",
            pdf_filename="IRDAI_reg.pdf",
            doc_type="regulation",
        )
        groups = group_by_product([m1, m2, m3])
        # Care Supreme should have 2 editions in one group
        care_group = groups.get("Care Health|Care Supreme", [])
        assert len(care_group) == 2
        # Regulation is its own group
        assert "IRDAI_reg.pdf" in groups


# ═══════════════════════════════════════════════════════════════════
# 8. Unknown metadata handling
# ═══════════════════════════════════════════════════════════════════


class TestUnknownMetadata:
    def test_metadata_with_missing_fields(self) -> None:
        """DocumentMetadata handles None/missing fields gracefully."""
        meta = DocumentMetadata(
            doc_id="x",
            pdf_filename="unknown.pdf",
        )
        assert meta.insurer is None
        assert meta.product_name is None
        assert meta.uin is None
        assert meta.edition is None
        d = meta.to_dict()
        assert "insurer" not in d  # None fields excluded from dict

    def test_metadata_roundtrip(self) -> None:
        meta = DocumentMetadata(
            doc_id="x",
            pdf_filename="test.pdf",
            insurer="Test Co",
            product_name="Test Product",
            uin="TSTHLIP23001V012223",
        )
        d = meta.to_dict()
        restored = DocumentMetadata.from_dict(d)
        assert restored.pdf_filename == meta.pdf_filename
        assert restored.insurer == meta.insurer

    def test_unknown_fields_ignored(self) -> None:
        """Extra fields in dict don't break from_dict."""
        d = {
            "doc_id": "x",
            "pdf_filename": "test.pdf",
            "unknown_future_field": True,
            "another_unknown": [1, 2, 3],
        }
        meta = DocumentMetadata.from_dict(d)
        assert meta.doc_id == "x"


# ═══════════════════════════════════════════════════════════════════
# 9. Chunk IDs
# ═══════════════════════════════════════════════════════════════════


class TestChunkIDs:
    def test_deterministic(self) -> None:
        id1 = _stable_id("test.pdf", "1", "0")
        id2 = _stable_id("test.pdf", "1", "0")
        assert id1 == id2

    def test_different_inputs_different_ids(self) -> None:
        id1 = _stable_id("test.pdf", "1", "0")
        id2 = _stable_id("test.pdf", "1", "1")
        assert id1 != id2

    def test_chunk_record_auto_id(self) -> None:
        chunk = ChunkRecord(
            chunk_id="",
            doc_id="doc1",
            pdf_filename="test.pdf",
            page_number=1,
            chunk_index=0,
            text="hello world",
            raw_text="hello world",
        )
        assert chunk.chunk_id != ""
        assert len(chunk.chunk_id) == 16


# ═══════════════════════════════════════════════════════════════════
# 10. Chunk–source alignment
# ═══════════════════════════════════════════════════════════════════


class TestChunkAlignment:
    def test_chunks_belong_to_correct_page(self) -> None:
        """Every chunk must reference the page it was created from."""
        pages = split_into_pages(SAMPLE_TXT, "test.pdf")
        for page_num, raw_text in pages:
            clean = preprocess(raw_text)
            if not clean:
                continue
            page = PageRecord(
                page_id=_stable_id("test.pdf", str(page_num)),
                doc_id="test",
                pdf_filename="test.pdf",
                page_number=page_num,
                raw_text=raw_text,
                clean_text=clean,
            )
            chunks = chunk_page(page)
            for c in chunks:
                assert c.page_number == page_num
                assert c.pdf_filename == "test.pdf"

    def test_chunks_have_text(self) -> None:
        """Chunks should have non-empty text."""
        page = PageRecord(
            page_id="p1",
            doc_id="test",
            pdf_filename="test.pdf",
            page_number=3,
            raw_text=split_into_pages(SAMPLE_TXT, "test.pdf")[2][1],
            clean_text=preprocess(split_into_pages(SAMPLE_TXT, "test.pdf")[2][1]),
        )
        chunks = chunk_page(page)
        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.text.strip()) > 0
            assert c.word_count > 0


# ═══════════════════════════════════════════════════════════════════
# 11. Reference-answer leakage prevention
# ═══════════════════════════════════════════════════════════════════


class TestLeakagePrevention:
    def test_question_strips_answer(self) -> None:
        """QuestionRecord.from_dict must strip 'answer' field."""
        data = {
            "id": "p01",
            "question": "What is covered?",
            "answer": "Everything is covered up to 5 lakh.",
            "sources": [{"doc": "test.pdf", "page": 6}],
        }
        q = QuestionRecord.from_dict(data)
        assert q.id == "p01"
        assert q.question == "What is covered?"
        # Answer and sources must NOT be accessible
        assert "answer" not in q.extra
        assert "sources" not in q.extra

    def test_question_preserves_other_fields(self) -> None:
        """Unknown non-answer fields are kept in extra."""
        data = {
            "id": "q01",
            "question": "Test?",
            "customer_product": "Care Supreme",
        }
        q = QuestionRecord.from_dict(data)
        assert q.extra["customer_product"] == "Care Supreme"

    def test_question_to_dict_no_answer(self) -> None:
        data = {
            "id": "q01",
            "question": "Test?",
            "answer": "Secret",
            "sources": [],
        }
        q = QuestionRecord.from_dict(data)
        d = q.to_dict()
        assert "answer" not in d
        assert "sources" not in d

    def test_load_questions_strips_answers(self, tmp_path: Path) -> None:
        """load_questions must strip reference answers from JSONL."""
        qfile = tmp_path / "questions.jsonl"
        lines = [
            json.dumps({
                "id": "p01",
                "question": "What room am I allowed?",
                "answer": "1% of sum insured",
                "sources": [{"doc": "test.pdf", "page": 6}],
            }),
            json.dumps({
                "id": "p02",
                "question": "How fast is cashless?",
                "answer": "1 hour",
                "sources": [{"doc": "test.pdf", "page": 9}],
            }),
        ]
        qfile.write_text("\n".join(lines), encoding="utf-8")
        questions = load_questions(qfile)
        assert len(questions) == 2
        for q in questions:
            assert "answer" not in q.extra
            assert "sources" not in q.extra


# ═══════════════════════════════════════════════════════════════════
# 12. Text preprocessing
# ═══════════════════════════════════════════════════════════════════


class TestPreprocessing:
    def test_spaced_out_words_collapsed(self) -> None:
        text = "a b n o r m a l condition"
        result = preprocess(text)
        assert "abnormal" in result

    def test_numbers_preserved(self) -> None:
        text = "Rs. 5,00,000 per year. 48 months waiting period."
        result = preprocess(text)
        assert "5,00,000" in result
        assert "48 months" in result

    def test_exclusion_codes_preserved(self) -> None:
        text = "Pre-Existing Diseases: Code- Excl01"
        result = preprocess(text)
        assert "Excl01" in result

    def test_percentages_preserved(self) -> None:
        text = "Co-payment of 20% is applicable"
        result = preprocess(text)
        assert "20%" in result

    def test_negations_preserved(self) -> None:
        text = "This benefit shall not be available"
        result = preprocess(text)
        assert "not" in result

    def test_conditional_language_preserved(self) -> None:
        text = "If the insured person is hospitalized for more than 24 hours"
        result = preprocess(text)
        assert "If" in result
        assert "more than 24 hours" in result

    def test_section_numbers_preserved(self) -> None:
        text = "3.2.1. Smart Select\n3.2.2. Room Rent Modification"
        result = preprocess(text)
        assert "3.2.1" in result
        assert "3.2.2" in result

    def test_excessive_blanks_collapsed(self) -> None:
        text = "Line 1\n\n\n\n\nLine 2"
        result = preprocess(text)
        assert "\n\n\n" not in result
        assert "Line 1" in result
        assert "Line 2" in result

    def test_multiple_spaces_collapsed(self) -> None:
        text = "word1    word2     word3"
        result = preprocess(text)
        assert "word1 word2 word3" in result

    def test_empty_input(self) -> None:
        assert preprocess("") == ""
        assert preprocess("   ") == ""


# ═══════════════════════════════════════════════════════════════════
# 13. Output schema serialisation
# ═══════════════════════════════════════════════════════════════════


class TestOutputSchemas:
    def test_answer_record_json(self) -> None:
        a = AnswerRecord(
            id="q01",
            answer="Room rent is 1% of sum insured.",
            citations=[Citation(doc="test.pdf", page=6)],
        )
        line = a.to_json_line()
        parsed = json.loads(line)
        assert parsed["id"] == "q01"
        assert parsed["citations"][0]["doc"] == "test.pdf"
        assert parsed["citations"][0]["page"] == 6

    def test_trace_record_json(self) -> None:
        t = TraceRecord(
            id="q01",
            passages=[
                RetrievedPassage(doc="test.pdf", page=6, text="excerpt", score=0.95)
            ],
        )
        line = t.to_json_line()
        parsed = json.loads(line)
        assert parsed["passages"][0]["text"] == "excerpt"


# ═══════════════════════════════════════════════════════════════════
# 14. Config
# ═══════════════════════════════════════════════════════════════════


class TestConfig:
    def test_default_reference_date(self) -> None:
        from datetime import date
        assert REFERENCE_DATE == date(2026, 12, 1)

    def test_config_pdf_text_dirs(self) -> None:
        cfg = AppConfig(corpus_dir=Path("my_corpus"))
        assert cfg.pdf_dir == Path("my_corpus/pdf")
        assert cfg.text_dir == Path("my_corpus/text")

    def test_config_env_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LLM_BASE_URL", "http://test:1234")
        monkeypatch.setenv("LLM_MODEL", "test-model")
        cfg = AppConfig()
        assert cfg.llm_base_url == "http://test:1234"
        assert cfg.llm_model == "test-model"


# ═══════════════════════════════════════════════════════════════════
# 15. Corpus integration tests (skip if corpus unavailable)
# ═══════════════════════════════════════════════════════════════════

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"
SKIP_CORPUS = not (CORPUS_DIR / "pdf").is_dir()


@pytest.mark.skipif(SKIP_CORPUS, reason="corpus not available")
class TestCorpusIntegration:
    """Tests that run against the actual supplied corpus."""

    def test_all_10_documents_ingested(self) -> None:
        config = AppConfig(corpus_dir=CORPUS_DIR)
        pages = ingest_corpus(config)
        # Should have pages from all 10 PDFs
        docs = {p.pdf_filename for p in pages}
        assert len(docs) == 10

    def test_page_counts_match_pdfs(self) -> None:
        config = AppConfig(corpus_dir=CORPUS_DIR)
        pages = ingest_corpus(config)

        # Group pages by PDF
        from collections import Counter
        page_counts: dict[str, int] = Counter()
        for p in pages:
            page_counts[p.pdf_filename] += 1

        # Every PDF should have pages (some empty pages may be skipped)
        for pdf_name in page_counts:
            assert page_counts[pdf_name] > 0

    def test_metadata_registry_complete(self) -> None:
        config = AppConfig(corpus_dir=CORPUS_DIR)
        pages = ingest_corpus(config)
        registry = build_metadata_registry(config, pages)
        assert len(registry) == 10

        # Check policies vs regulations
        policies = [m for m in registry if m.doc_type == "policy"]
        regulations = [m for m in registry if m.doc_type == "regulation"]
        assert len(policies) == 8
        assert len(regulations) == 2

    def test_edition_groups(self) -> None:
        config = AppConfig(corpus_dir=CORPUS_DIR)
        pages = ingest_corpus(config)
        registry = build_metadata_registry(config, pages)
        groups = group_by_product(registry)

        # Care Supreme and ReAssure 2.0 each have 2 editions
        multi_edition = {k: v for k, v in groups.items() if len(v) > 1}
        assert len(multi_edition) >= 2  # At least Care Supreme and ReAssure 2.0

    def test_chunking_produces_output(self) -> None:
        config = AppConfig(corpus_dir=CORPUS_DIR)
        pages = ingest_corpus(config)
        chunks = chunk_corpus(pages, config)
        assert len(chunks) > 100  # Should produce many chunks

        # Every chunk belongs to exactly one page
        for c in chunks:
            assert c.page_number >= 1
            assert c.pdf_filename.endswith(".pdf")
            assert c.chunk_id != ""
            assert c.word_count > 0

    def test_load_practice_questions(self) -> None:
        qpath = CORPUS_DIR.parent / "questions_practice.jsonl"
        if not qpath.exists():
            pytest.skip("Practice questions not available")
        questions = load_questions(qpath)
        assert len(questions) == 6
        for q in questions:
            assert "answer" not in q.extra
            assert "sources" not in q.extra
