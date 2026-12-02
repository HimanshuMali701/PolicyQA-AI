"""
Document ingestion for PolicyQA-AI.

Responsibilities
----------------
1. Load extracted text from ``corpus/text/`` as the primary source.
2. Split on ``--- page N ---`` markers into physical PDF pages.
3. Fall back to PyMuPDF extraction when a TXT file is missing.
4. Match each TXT file to its corresponding PDF by stem.
5. Validate page counts against the actual PDFs.
6. Apply conservative text preprocessing (see ``preprocess``).
7. Produce ``PageRecord`` objects ready for chunking.

**No reference answers or practice questions are read here.**
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Sequence

from .config import AppConfig, PAGE_MARKER_PATTERN
from .schemas import PageRecord, _stable_id

logger = logging.getLogger(__name__)

# ── compiled patterns ────────────────────────────────────────────────

_PAGE_RE = re.compile(PAGE_MARKER_PATTERN, re.MULTILINE | re.IGNORECASE)

# Spaced-out word artefact (≥3 single-char tokens separated by spaces):
# e.g. "a b n o r m a l" → "abnormal"
_SPACED_WORD_RE = re.compile(
    r"(?<!\S)((?:[A-Za-z0-9₹\u0900-\u097F])\s){3,}(?:[A-Za-z0-9₹\u0900-\u097F])(?!\S)"
)

# Excessive blank lines (more than 2 consecutive newlines)
_EXCESS_BLANKS_RE = re.compile(r"\n{3,}")

# Multiple spaces within a line (but keep leading indent)
_MULTI_SPACE_RE = re.compile(r"(?<=\S) {2,}")

# ── text file reading ───────────────────────────────────────────────


def _read_text_file(path: Path) -> str:
    """Read a text file as UTF-8, handling optional BOM."""
    return path.read_text(encoding="utf-8-sig", errors="replace")


# ── PDF fallback extraction ─────────────────────────────────────────


def _extract_pages_from_pdf(pdf_path: Path) -> list[tuple[int, str]]:
    """
    Extract text from a PDF using PyMuPDF, returning (page_number, text)
    tuples.  Page numbers are 1-based.
    """
    try:
        import pymupdf  # noqa: F811
    except ImportError:
        import fitz as pymupdf  # older PyMuPDF API

    pages: list[tuple[int, str]] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text")
            pages.append((i + 1, text))
    finally:
        doc.close()
    return pages


def _get_pdf_page_count(pdf_path: Path) -> int | None:
    """Return the number of pages in a PDF, or None on error."""
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError:
            return None
    try:
        doc = pymupdf.open(str(pdf_path))
        count = len(doc)
        doc.close()
        return count
    except Exception:
        return None


# ── TXT → PDF matching ──────────────────────────────────────────────


def txt_to_pdf_filename(txt_name: str) -> str:
    """
    Derive the PDF filename from a TXT filename.

    Both share the same stem; only the extension differs.
    """
    stem = Path(txt_name).stem
    return stem + ".pdf"


def pdf_to_txt_filename(pdf_name: str) -> str:
    """Derive the TXT filename from a PDF filename."""
    stem = Path(pdf_name).stem
    return stem + ".txt"


# ── text preprocessing ──────────────────────────────────────────────


def _fix_spaced_word(match: re.Match) -> str:
    """Collapse 'a b n o r m a l' → 'abnormal'."""
    return match.group(0).replace(" ", "")


def preprocess(text: str) -> str:
    """
    Conservative text cleaning for retrieval indexing.

    Preserves:
    - Numerical values, percentages, currency amounts
    - Waiting periods, section/clause numbers
    - Exclusion codes (Excl01 etc.)
    - UINs
    - Negations and conditional language
    - Table row relationships (we only normalise whitespace)
    - Unicode ₹ and Hindi characters

    Removes / normalises:
    - Spaced-out word artefacts from PDF extraction
    - Excessive blank lines (collapse to max 2 newlines)
    - Multiple spaces within a line (collapse to 1)
    - Leading/trailing whitespace per line
    """
    if not text:
        return ""

    # 1. Fix spaced-out words (PDF justified-text artefact)
    text = _SPACED_WORD_RE.sub(_fix_spaced_word, text)

    # 2. Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Trim trailing whitespace per line, but keep leading indent
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # 4. Collapse excessive blank lines
    text = _EXCESS_BLANKS_RE.sub("\n\n", text)

    # 5. Collapse multiple spaces within a line
    text = _MULTI_SPACE_RE.sub(" ", text)

    return text.strip()


# ── page splitting ──────────────────────────────────────────────────


def split_into_pages(
    text: str, pdf_filename: str
) -> list[tuple[int, str]]:
    """
    Split extracted text on ``--- page N ---`` markers.

    Returns a list of ``(page_number, page_text)`` tuples.
    Page numbers come from the markers themselves (1-based physical PDF pages).

    If no markers are found, the entire text is treated as page 1 with a
    warning.  Duplicate or out-of-order markers are logged but tolerated.
    """
    markers = list(_PAGE_RE.finditer(text))
    if not markers:
        logger.warning(
            "%s: no page markers found; treating entire text as page 1",
            pdf_filename,
        )
        return [(1, text.strip())]

    pages: list[tuple[int, str]] = []
    seen: set[int] = set()

    for idx, match in enumerate(markers):
        page_num = int(match.group(1))
        if page_num in seen:
            logger.warning(
                "%s: duplicate page marker for page %d", pdf_filename, page_num
            )
        seen.add(page_num)

        # Text runs from after this marker to before the next marker
        start = match.end()
        end = markers[idx + 1].start() if idx + 1 < len(markers) else len(text)
        page_text = text[start:end].strip()
        pages.append((page_num, page_text))

    return pages


# ── main ingest function ────────────────────────────────────────────


def ingest_corpus(config: AppConfig) -> list[PageRecord]:
    """
    Load all documents from the corpus and return ``PageRecord`` objects.

    Strategy:
    1. Enumerate PDFs in ``corpus/pdf/`` – these define the canonical
       document set and their exact filenames.
    2. For each PDF, look for a matching TXT file in ``corpus/text/``.
    3. If a TXT exists, parse it via page markers.
    4. Otherwise, fall back to PyMuPDF extraction.
    5. Validate page counts against the actual PDFs.
    6. Skip truly empty pages for indexing but preserve their numbering.
    """
    pdf_dir = config.pdf_dir
    text_dir = config.text_dir

    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF corpus directory not found: {pdf_dir}")

    pdf_files = sorted(p.name for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf")
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {pdf_dir}")

    logger.info("Found %d PDFs in %s", len(pdf_files), pdf_dir)

    all_pages: list[PageRecord] = []
    errors: list[str] = []

    for pdf_name in pdf_files:
        pdf_path = pdf_dir / pdf_name
        txt_name = pdf_to_txt_filename(pdf_name)
        txt_path = text_dir / txt_name
        doc_id = _stable_id(pdf_name)

        pages: list[tuple[int, str]]

        if txt_path.is_file():
            logger.info("Loading TXT: %s", txt_name)
            raw = _read_text_file(txt_path)
            pages = split_into_pages(raw, pdf_name)
        else:
            logger.warning("TXT missing for %s – using PDF extraction", pdf_name)
            try:
                pages = _extract_pages_from_pdf(pdf_path)
            except Exception as exc:
                msg = f"Failed to extract {pdf_name}: {exc}"
                logger.error(msg)
                errors.append(msg)
                continue

        # Validate page count against the actual PDF
        expected_count = _get_pdf_page_count(pdf_path)
        if expected_count is not None and len(pages) != expected_count:
            logger.warning(
                "%s: TXT has %d pages but PDF has %d pages",
                pdf_name,
                len(pages),
                expected_count,
            )

        # Build PageRecords
        for page_num, raw_text in pages:
            clean = preprocess(raw_text)
            word_count = len(clean.split()) if clean else 0

            # Skip truly empty pages for indexing but log them
            if word_count == 0:
                logger.debug(
                    "%s page %d: empty after preprocessing – skipped for indexing",
                    pdf_name,
                    page_num,
                )
                continue

            page_id = _stable_id(pdf_name, str(page_num))
            record = PageRecord(
                page_id=page_id,
                doc_id=doc_id,
                pdf_filename=pdf_name,
                page_number=page_num,
                raw_text=raw_text,
                clean_text=clean,
                word_count=word_count,
            )
            all_pages.append(record)

    if errors:
        logger.error("Ingestion completed with %d error(s)", len(errors))

    logger.info(
        "Ingested %d pages from %d documents",
        len(all_pages),
        len(pdf_files),
    )
    return all_pages


def load_questions(path: Path) -> list:
    """
    Load questions from a JSONL file.

    Uses ``QuestionRecord.from_dict`` which strips reference answers.
    """
    from .schemas import QuestionRecord

    questions = []
    with open(path, encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = __import__("json").loads(line)
                questions.append(QuestionRecord.from_dict(data))
            except Exception as exc:
                logger.warning("Skipping line %d: %s", line_no, exc)
    return questions
