"""
Page-aware, section-sensitive chunking for PolicyQA-AI.

Design principles
-----------------
* Every chunk belongs to exactly one physical PDF page.
* Chunks target 180–250 words with 30–50 words of overlap.
* Splits prefer paragraph → sentence → clause boundaries.
* Section headings are carried into chunks as context.
* Tables are kept intact where possible (never silently split
  mid-row in a way that makes numerical values misleading).
* Each chunk has a deterministic ID: SHA-256(pdf_filename|page|index).
* Normalised retrieval text and raw source text are stored separately.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .config import AppConfig
from .schemas import ChunkRecord, PageRecord, RetrievalWindow, _stable_id

logger = logging.getLogger(__name__)

# ── section-heading detection ────────────────────────────────────────

# Matches lines like "3.1.2 Benefit : Hospitalization Expenses"
# or "4. Exclusions" or "Chapter I" etc.
_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:\d+\.)+\s*\d*\.?\s+"          # numbered: 3.1.2 ... or 4. ...
    r"|(?:Chapter|Section|Part|Schedule|Annexure|Annex)\s"   # named
    r"|[A-Z][A-Z\s]{4,}$"             # ALL CAPS line (≥5 chars)
    r")",
    re.MULTILINE,
)


def _detect_heading(line: str) -> str | None:
    """Return the line if it looks like a section heading, else None."""
    stripped = line.strip()
    if not stripped:
        return None
    if _HEADING_RE.match(stripped):
        return stripped
    return None


# ── paragraph splitting ─────────────────────────────────────────────

def _split_into_paragraphs(text: str) -> list[str]:
    """
    Split page text into natural paragraphs.

    Uses double-newline or newline-before-numbered-section as separators.
    """
    # Split on blank lines
    raw_paras = re.split(r"\n\s*\n", text)
    paragraphs: list[str] = []

    for para in raw_paras:
        para = para.strip()
        if para:
            paragraphs.append(para)

    return paragraphs


# ── sentence splitting (conservative) ───────────────────────────────

_SENTENCE_END_RE = re.compile(
    r"(?<=[.!?;])\s+(?=[A-Z(0-9\"'])"
)


def _split_into_sentences(text: str) -> list[str]:
    """
    Split text into approximate sentence boundaries.

    Conservative: only splits after sentence-ending punctuation followed
    by an uppercase letter or digit.  Preserves abbreviations like
    'Rs.', 'No.', 'Sr.', 'Excl01'.
    """
    parts = _SENTENCE_END_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


# ── table detection ─────────────────────────────────────────────────

_TABLE_INDICATOR_RE = re.compile(
    r"(?:"
    r"\|\s*\S"                          # pipe-delimited
    r"|(?:Rs\.?\s*[\d,]+)"             # currency amounts
    r"|(?:Sr\.\s*No\.)"               # serial number headers
    r"|(?:Sum\s+Insured)"             # common table header
    r"|(?:Benefit\s+.*?\s+Limit)"     # benefit-limit tables
    r")"
)


def _looks_like_table(text: str) -> bool:
    """Heuristic: does this paragraph look like it contains table data?"""
    lines = text.strip().split("\n")
    if len(lines) < 2:
        return False
    # Count lines with table-like patterns
    table_lines = sum(1 for l in lines if _TABLE_INDICATOR_RE.search(l))
    return table_lines >= 2


# ── chunking engine ─────────────────────────────────────────────────


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_page(
    page: PageRecord,
    target_words: int = 215,
    min_words: int = 60,
    max_words: int = 280,
    overlap_words: int = 40,
) -> list[ChunkRecord]:
    """
    Chunk a single page's clean text into retrieval-sized passages.

    Algorithm:
    1. Split the page into paragraphs.
    2. Track the current section heading.
    3. Accumulate paragraphs until the chunk reaches target size.
    4. If a single paragraph exceeds max_words, split on sentences.
    5. Create overlap by carrying trailing sentences from the previous chunk.
    6. Tables are kept as whole paragraphs when possible.
    """
    text = page.clean_text
    raw_text = page.raw_text

    if not text.strip():
        return []

    paragraphs = _split_into_paragraphs(text)
    if not paragraphs:
        return []

    # Also split raw text into paragraphs for evidence alignment
    raw_paragraphs = _split_into_paragraphs(raw_text)

    chunks: list[ChunkRecord] = []
    current_paras: list[str] = []
    current_raw_paras: list[str] = []
    current_words = 0
    current_heading = ""
    chunk_index = 0

    def _flush() -> None:
        nonlocal current_paras, current_raw_paras, current_words, chunk_index

        if not current_paras:
            return

        chunk_text = "\n\n".join(current_paras).strip()
        chunk_raw = "\n\n".join(current_raw_paras).strip()

        if not chunk_text:
            current_paras = []
            current_raw_paras = []
            current_words = 0
            return

        # Prepend section heading for context if available
        retrieval_text = chunk_text
        if current_heading and not chunk_text.startswith(current_heading):
            retrieval_text = f"[{current_heading}]\n{chunk_text}"

        chunk = ChunkRecord(
            chunk_id="",  # filled by __post_init__
            doc_id=page.doc_id,
            pdf_filename=page.pdf_filename,
            page_number=page.page_number,
            chunk_index=chunk_index,
            text=retrieval_text,
            raw_text=chunk_raw,
            section_heading=current_heading,
            page_id=page.page_id,
        )
        chunks.append(chunk)
        chunk_index += 1

        # Keep overlap material (last N words)
        if overlap_words > 0 and current_paras:
            overlap_text = " ".join(chunk_text.split()[-overlap_words:])
            current_paras = [overlap_text]
            current_raw_paras = [overlap_text]  # overlap uses clean text
            current_words = _word_count(overlap_text)
        else:
            current_paras = []
            current_raw_paras = []
            current_words = 0

    for i, para in enumerate(paragraphs):
        # Check for section heading
        heading = _detect_heading(para.split("\n")[0])
        if heading:
            current_heading = heading

        para_words = _word_count(para)

        # If this paragraph is a table, try to keep it whole
        if _looks_like_table(para) and para_words <= max_words:
            if current_words > 0:
                _flush()
            raw_para = raw_paragraphs[i] if i < len(raw_paragraphs) else para
            current_paras.append(para)
            current_raw_paras.append(raw_para)
            current_words = para_words
            _flush()
            continue

        # If a single paragraph exceeds max_words, split on sentences
        if para_words > max_words:
            if current_words > 0:
                _flush()
            sentences = _split_into_sentences(para)
            for sent in sentences:
                sent_words = _word_count(sent)
                if current_words + sent_words > max_words and current_words >= min_words:
                    _flush()
                current_paras.append(sent)
                raw_para = raw_paragraphs[i] if i < len(raw_paragraphs) else para
                current_raw_paras.append(sent)  # sentence from clean text
                current_words += sent_words
            continue

        # Normal accumulation
        if current_words + para_words > target_words and current_words >= min_words:
            _flush()

        raw_para = raw_paragraphs[i] if i < len(raw_paragraphs) else para
        current_paras.append(para)
        current_raw_paras.append(raw_para)
        current_words += para_words

    # Flush remainder
    if current_paras and current_words > overlap_words:
        # Don't create a chunk that's just overlap
        _flush()

    # Remove any chunks that are purely overlap from the last flush
    # (the final _flush creates overlap material that isn't used)

    return chunks


# ── corpus-level chunking ───────────────────────────────────────────


def chunk_corpus(
    pages: Sequence[PageRecord],
    config: AppConfig,
) -> list[ChunkRecord]:
    """
    Chunk all pages into retrieval-sized passages.

    Returns all chunks sorted by (pdf_filename, page_number, chunk_index).
    """
    all_chunks: list[ChunkRecord] = []

    for page in pages:
        page_chunks = chunk_page(
            page,
            target_words=config.chunk_target_words,
            min_words=config.chunk_min_words,
            max_words=config.chunk_max_words,
            overlap_words=config.chunk_overlap_words,
        )
        all_chunks.extend(page_chunks)

    all_chunks.sort(
        key=lambda c: (c.pdf_filename, c.page_number, c.chunk_index)
    )

    logger.info("Created %d chunks from %d pages", len(all_chunks), len(pages))
    return all_chunks


# ── neighbor lookups ────────────────────────────────────────────────


def build_chunk_index(
    chunks: Sequence[ChunkRecord],
) -> dict[str, ChunkRecord]:
    """Build a dict mapping chunk_id → ChunkRecord."""
    return {c.chunk_id: c for c in chunks}


def get_neighboring_chunks(
    chunk: ChunkRecord,
    all_chunks: Sequence[ChunkRecord],
    window: int = 1,
) -> list[ChunkRecord]:
    """
    Return chunks from the same document within ±window pages.

    Useful for retrieval expansion in later phases.
    """
    neighbors: list[ChunkRecord] = []
    for c in all_chunks:
        if c.pdf_filename != chunk.pdf_filename:
            continue
        if c.chunk_id == chunk.chunk_id:
            continue
        if abs(c.page_number - chunk.page_number) <= window:
            neighbors.append(c)
    return neighbors


# ── token-aware retrieval windows (Phase 2) ─────────────────────────

_SENTENCE_SPLIT_WITH_HINDI_RE = re.compile(
    r"(?:(?<=[.!?;])|(?<=।))\s+"
)


@dataclass
class WindowBuildStats:
    """Summary statistics from building token-aware retrieval windows."""

    original_chunks: int = 0
    oversized_chunks: int = 0
    total_windows: int = 0
    min_tokens: int = 0
    max_tokens: int = 0
    mean_tokens: float = 0.0
    median_tokens: int = 0


class _TokenizerAdapter:
    """Uniform wrapper around HuggingFace tokenizers or simple callables."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer

    def encode(self, text: str) -> list[int]:
        if hasattr(self._tok, "encode"):
            # HuggingFace PreTrainedTokenizerFast / PreTrainedTokenizer
            try:
                return list(self._tok.encode(text, add_special_tokens=False))
            except TypeError:
                return list(self._tok.encode(text))
        if callable(self._tok):
            return list(self._tok(text))
        raise TypeError(f"Unsupported tokenizer type: {type(self._tok)}")

    def decode(self, token_ids: Sequence[int]) -> str:
        if hasattr(self._tok, "decode"):
            try:
                return self._tok.decode(list(token_ids), skip_special_tokens=True)
            except TypeError:
                return self._tok.decode(list(token_ids))
        # Fallback for mock tokenizers that return dummy ints
        return " ".join(str(t) for t in token_ids)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encode(text))


def _split_oversized_unit_by_tokens(
    unit: str,
    adapter: _TokenizerAdapter,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split a single unit that exceeds ``max_tokens`` using token IDs."""
    ids = adapter.encode(unit)
    if len(ids) <= max_tokens:
        return [unit]

    if not hasattr(adapter._tok, "decode"):
        # Mock tokenizer fallback: split by words proportionally
        words = unit.split()
        if len(words) <= 1:
            return [unit]
        step = max(1, int(len(words) * max_tokens / max(1, len(ids))))
        ov = max(0, int(len(words) * overlap_tokens / max(1, len(ids))))
        parts: list[str] = []
        idx = 0
        while idx < len(words):
            end = min(len(words), idx + step)
            parts.append(" ".join(words[idx:end]))
            if end >= len(words):
                break
            idx = max(idx + 1, end - ov)
        return parts

    parts = []
    step = max(1, max_tokens - overlap_tokens)
    for start in range(0, len(ids), step):
        slice_ids = ids[start : start + max_tokens]
        decoded = adapter.decode(slice_ids).strip()
        if decoded:
            # Verify decoded length doesn't exceed max_tokens after re-encoding
            if adapter.count(decoded) > max_tokens and len(slice_ids) > 1:
                decoded = adapter.decode(slice_ids[: max(1, max_tokens - 4)]).strip()
            if decoded:
                parts.append(decoded)
        if start + max_tokens >= len(ids):
            break
    return parts


def _split_chunk_into_units(
    text: str,
    adapter: _TokenizerAdapter,
    max_tokens: int,
    overlap_tokens: int,
) -> tuple[list[str], str]:
    """
    Split an oversized chunk into sentence/clause/line units.

    Returns ``(units, header_prefix)`` where ``header_prefix`` is non-empty
    for table-like chunks that have an identifiable header line.
    """
    is_table = _looks_like_table(text)
    header_prefix = ""

    if is_table:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= 2:
            # Keep first line as table header if it is reasonably short
            if adapter.count(lines[0]) <= max_tokens // 3:
                header_prefix = lines[0]
                raw_units = lines[1:]
            else:
                raw_units = lines
        else:
            raw_units = lines
    else:
        raw_units = []
        for para in _split_into_paragraphs(text):
            # Split by sentence (supporting English + Hindi danda)
            sents = [
                s.strip()
                for s in _SENTENCE_SPLIT_WITH_HINDI_RE.split(para)
                if s.strip()
            ]
            for s in sents:
                if adapter.count(s) > max_tokens:
                    # Try splitting on newlines or clauses (commas/colons)
                    sub_lines = [ln.strip() for ln in s.split("\n") if ln.strip()]
                    if len(sub_lines) > 1:
                        raw_units.extend(sub_lines)
                    else:
                        raw_units.append(s)
                else:
                    raw_units.append(s)

    # Ensure every unit is <= max_tokens
    final_units: list[str] = []
    budget = max(16, max_tokens - (adapter.count(header_prefix) + 2 if header_prefix else 0))
    for u in raw_units:
        if adapter.count(u) <= budget:
            final_units.append(u)
        else:
            final_units.extend(
                _split_oversized_unit_by_tokens(u, adapter, budget, overlap_tokens)
            )
    return final_units, header_prefix


def build_retrieval_windows(
    chunks: Sequence[ChunkRecord],
    tokenizer: Any,
    target_tokens: int = 350,
    max_tokens: int = 440,
    overlap_tokens: int = 50,
    max_embedding_tokens: int = 512,
    special_tokens: int = 4,
) -> tuple[list[RetrievalWindow], WindowBuildStats]:
    """
    Convert ``ChunkRecord`` objects into token-bounded ``RetrievalWindow`` objects.

    * Never crosses physical page boundaries (windows inherit parent chunk's page).
    * Preserves deterministic IDs, parent chunk IDs, filenames, and page numbers.
    * Guarantees every window satisfies ``token_count + special_tokens <= max_embedding_tokens``.
    """
    adapter = _TokenizerAdapter(tokenizer)
    effective_max = min(max_tokens, max_embedding_tokens - special_tokens)
    effective_target = min(target_tokens, effective_max)

    windows: list[RetrievalWindow] = []
    oversized_count = 0

    for chunk in chunks:
        tok_count = adapter.count(chunk.text)
        if tok_count <= effective_max:
            windows.append(
                RetrievalWindow(
                    window_id=_stable_id(chunk.chunk_id, "0", "txt"),
                    parent_chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    pdf_filename=chunk.pdf_filename,
                    page_number=chunk.page_number,
                    window_index=0,
                    text=chunk.text,
                    raw_text=chunk.raw_text,
                    section_heading=chunk.section_heading,
                    token_count=tok_count,
                    char_start=0,
                    char_end=len(chunk.text),
                    is_table_derived=False,
                )
            )
            continue

        oversized_count += 1
        units, header_prefix = _split_chunk_into_units(
            chunk.text, adapter, effective_max, overlap_tokens
        )
        heading_prefix = (
            f"[{chunk.section_heading}]\n"
            if chunk.section_heading and not chunk.text.startswith(f"[{chunk.section_heading}]")
            else ""
        )
        prefix_str = ""
        if header_prefix:
            prefix_str = f"{header_prefix}\n"
        elif heading_prefix:
            prefix_str = heading_prefix

        prefix_tokens = adapter.count(prefix_str) if prefix_str else 0

        cur_units: list[str] = []
        cur_tokens = prefix_tokens
        win_idx = 0
        search_pos = 0

        def _emit(units_to_emit: list[str]) -> None:
            nonlocal win_idx, search_pos
            body = "\n".join(units_to_emit).strip()
            if not body:
                return
            if prefix_str and not body.startswith(prefix_str.strip()):
                win_text = f"{prefix_str}{body}".strip()
            else:
                win_text = body

            w_toks = adapter.count(win_text)
            if w_toks > effective_max:
                # Hard safety trim by tokens
                trimmed = _split_oversized_unit_by_tokens(
                    win_text, adapter, effective_max, overlap_tokens
                )
                for part in trimmed:
                    ptoks = adapter.count(part)
                    c_start = chunk.text.find(part[:40], search_pos)
                    if c_start == -1:
                        c_start = search_pos
                    c_end = min(len(chunk.text), c_start + len(part))
                    search_pos = max(search_pos, c_start)
                    windows.append(
                        RetrievalWindow(
                            window_id=_stable_id(chunk.chunk_id, str(win_idx), "txt"),
                            parent_chunk_id=chunk.chunk_id,
                            doc_id=chunk.doc_id,
                            pdf_filename=chunk.pdf_filename,
                            page_number=chunk.page_number,
                            window_index=win_idx,
                            text=part,
                            raw_text=part,
                            section_heading=chunk.section_heading,
                            token_count=ptoks,
                            char_start=c_start,
                            char_end=c_end,
                            is_table_derived=False,
                        )
                    )
                    win_idx += 1
                return

            c_start = chunk.text.find(units_to_emit[0][:40], search_pos)
            if c_start == -1:
                c_start = search_pos
            c_end = min(len(chunk.text), c_start + len(body))
            search_pos = max(search_pos, c_start)

            windows.append(
                RetrievalWindow(
                    window_id=_stable_id(chunk.chunk_id, str(win_idx), "txt"),
                    parent_chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    pdf_filename=chunk.pdf_filename,
                    page_number=chunk.page_number,
                    window_index=win_idx,
                    text=win_text,
                    raw_text=body,
                    section_heading=chunk.section_heading,
                    token_count=w_toks,
                    char_start=c_start,
                    char_end=c_end,
                    is_table_derived=False,
                )
            )
            win_idx += 1

        for unit in units:
            u_toks = adapter.count(unit)
            if cur_units and (cur_tokens + u_toks > effective_target or cur_tokens + u_toks > effective_max):
                _emit(cur_units)
                # Build overlap from trailing units
                ov_units: list[str] = []
                ov_toks = prefix_tokens
                for prev in reversed(cur_units):
                    pt = adapter.count(prev)
                    if ov_toks + pt <= overlap_tokens + prefix_tokens:
                        ov_units.insert(0, prev)
                        ov_toks += pt
                    else:
                        break
                cur_units = ov_units
                cur_tokens = ov_toks

            cur_units.append(unit)
            cur_tokens += u_toks

        if cur_units:
            _emit(cur_units)

    tok_counts = [w.token_count for w in windows]
    stats = WindowBuildStats(
        original_chunks=len(chunks),
        oversized_chunks=oversized_count,
        total_windows=len(windows),
        min_tokens=min(tok_counts) if tok_counts else 0,
        max_tokens=max(tok_counts) if tok_counts else 0,
        mean_tokens=(sum(tok_counts) / len(tok_counts)) if tok_counts else 0.0,
        median_tokens=sorted(tok_counts)[len(tok_counts) // 2] if tok_counts else 0,
    )
    return windows, stats


# ── targeted PDF table extraction (Phase 2) ─────────────────────────


def _normalize_table_cell(cell: str | None) -> str:
    """Normalize whitespace and common PDF ligatures in a table cell."""
    if not cell:
        return ""
    txt = (
        cell.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )
    return re.sub(r"\s+", " ", txt).strip()


def _format_table_rows(rows: list[list[str | None]]) -> list[str]:
    """
    Convert extracted PDF table cells into clean pipe-delimited lines,
    merging vertically split continuation rows (where leading key columns
    are empty) into the preceding logical data row.
    """
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [_normalize_table_cell(c) for c in row]
        if not any(cells):
            continue
        # Merge continuation row into previous data row when leading key cell is empty
        # and at least one non-empty cell exists (common for merged PDF cells).
        if len(cleaned_rows) >= 2 and not cells[0]:
            non_empty = sum(1 for c in cells if c)
            if 0 < non_empty <= max(1, len(cells) // 2):
                prev = cleaned_rows[-1]
                for idx, val in enumerate(cells):
                    if not val:
                        continue
                    if idx < len(prev):
                        prev[idx] = f"{prev[idx]} / {val}" if prev[idx] else val
                    else:
                        prev.append(val)
                continue
        cleaned_rows.append(cells)

    return ["| " + " | ".join(cells) + " |" for cells in cleaned_rows]


def extract_table_windows_for_corpus(
    config: AppConfig,
    pages: Sequence[PageRecord],
    tokenizer: Any,
    max_tokens: int = 440,
    max_embedding_tokens: int = 512,
    special_tokens: int = 4,
) -> list[RetrievalWindow]:
    """
    Targeted PyMuPDF ``find_tables()`` extraction for pages that contain
    table-like patterns in their extracted text.

    * Avoids duplicating all corpus pages (only runs on pages with table
      indicators and only emits windows when structured tables are found).
    * Preserves exact PDF filename, physical page number, and row/column
      alignment without inventing missing cells.
    * Marks every emitted window with ``is_table_derived=True``.
    """
    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError:
            logger.warning("PyMuPDF not available; skipping targeted table extraction")
            return []

    adapter = _TokenizerAdapter(tokenizer)
    effective_max = min(max_tokens, max_embedding_tokens - special_tokens)

    # Group candidate pages by PDF filename
    pages_by_pdf: dict[str, list[PageRecord]] = {}
    for p in pages:
        if _looks_like_table(p.clean_text):
            pages_by_pdf.setdefault(p.pdf_filename, []).append(p)

    table_windows: list[RetrievalWindow] = []

    for pdf_name, candidate_pages in sorted(pages_by_pdf.items()):
        pdf_path = config.pdf_dir / pdf_name
        if not pdf_path.is_file():
            continue

        try:
            doc = pymupdf.open(str(pdf_path))
        except Exception as exc:
            logger.warning("Could not open %s for table extraction: %s", pdf_name, exc)
            continue

        try:
            for page_rec in candidate_pages:
                if page_rec.page_number < 1 or page_rec.page_number > len(doc):
                    continue
                pdf_page = doc[page_rec.page_number - 1]
                try:
                    tabs = pdf_page.find_tables()
                except Exception:
                    continue

                if not tabs or not getattr(tabs, "tables", None):
                    continue

                for tbl_idx, tbl in enumerate(tabs.tables):
                    raw_rows = tbl.extract()
                    if not raw_rows or len(raw_rows) < 2:
                        continue
                    col_count = max(len(r) for r in raw_rows)
                    if col_count < 2:
                        continue

                    formatted_lines = _format_table_rows(raw_rows)
                    if len(formatted_lines) < 2:
                        continue

                    # Require at least some numeric or structured content
                    joined = "\n".join(formatted_lines)
                    if len(joined.split()) < 6:
                        continue

                    header_line = formatted_lines[0]
                    data_lines = formatted_lines[1:]
                    header_toks = adapter.count(header_line) + 6

                    # Split into row groups if table exceeds effective_max
                    cur_group: list[str] = []
                    cur_toks = header_toks
                    part_idx = 0

                    def _emit_table_group(grp: list[str]) -> None:
                        nonlocal part_idx
                        body = "\n".join([header_line] + grp)
                        retrieval_txt = f"[Structured Table | {pdf_name} p.{page_rec.page_number}]\n{body}"
                        toks = adapter.count(retrieval_txt)
                        if toks > effective_max:
                            # Trim cleanly by token budget if a single row is huge
                            for sub in _split_oversized_unit_by_tokens(
                                retrieval_txt, adapter, effective_max, 20
                            ):
                                table_windows.append(
                                    RetrievalWindow(
                                        window_id=_stable_id(
                                            page_rec.page_id, f"tbl{tbl_idx}", str(part_idx)
                                        ),
                                        parent_chunk_id=page_rec.page_id,
                                        doc_id=page_rec.doc_id,
                                        pdf_filename=pdf_name,
                                        page_number=page_rec.page_number,
                                        window_index=part_idx,
                                        text=sub,
                                        raw_text=body,
                                        section_heading="Structured Table",
                                        token_count=adapter.count(sub),
                                        is_table_derived=True,
                                    )
                                )
                                part_idx += 1
                            return

                        table_windows.append(
                            RetrievalWindow(
                                window_id=_stable_id(
                                    page_rec.page_id, f"tbl{tbl_idx}", str(part_idx)
                                ),
                                parent_chunk_id=page_rec.page_id,
                                doc_id=page_rec.doc_id,
                                pdf_filename=pdf_name,
                                page_number=page_rec.page_number,
                                window_index=part_idx,
                                text=retrieval_txt,
                                raw_text=body,
                                section_heading="Structured Table",
                                token_count=toks,
                                is_table_derived=True,
                            )
                        )
                        part_idx += 1

                    for row_line in data_lines:
                        rtoks = adapter.count(row_line)
                        if cur_group and cur_toks + rtoks > effective_max:
                            _emit_table_group(cur_group)
                            cur_group = []
                            cur_toks = header_toks
                        cur_group.append(row_line)
                        cur_toks += rtoks

                    if cur_group:
                        _emit_table_group(cur_group)
        finally:
            doc.close()

    logger.info("Extracted %d structured table windows", len(table_windows))
    return table_windows


_BORDERLESS_TABLE_CACHE: dict[tuple[str, int], str | None] = {}
_BORDERLESS_HEADER_RE = re.compile(
    r"(?:Sum\s+Insured|S\.?\s*No|SL\b|Optional\s+cover|Benefit|Limit)",
    re.IGNORECASE,
)


def extract_borderless_table_from_page(
    pdf_path: Path,
    page_number: int,
) -> str | None:
    """
    Lazy layout-aware borderless table extraction for a single retrieved PDF page
    using PyMuPDF ``page.get_text("words")`` coordinate clustering.

    Results are cached in-process per ``(pdf_path, page_number)``.
    Returns a pipe-delimited table string if a multi-column numbered table
    is reliably detected, else ``None``.
    """
    key = (str(pdf_path), page_number)
    if key in _BORDERLESS_TABLE_CACHE:
        return _BORDERLESS_TABLE_CACHE[key]

    result: str | None = None
    if not pdf_path.is_file() or page_number < 1:
        _BORDERLESS_TABLE_CACHE[key] = None
        return None

    try:
        import pymupdf
    except ImportError:
        try:
            import fitz as pymupdf
        except ImportError:
            _BORDERLESS_TABLE_CACHE[key] = None
            return None

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception:
        _BORDERLESS_TABLE_CACHE[key] = None
        return None

    try:
        if page_number > len(doc):
            _BORDERLESS_TABLE_CACHE[key] = None
            return None
        words = sorted(doc[page_number - 1].get_text("words"), key=lambda w: (w[1], w[0]))
        if len(words) < 12:
            _BORDERLESS_TABLE_CACHE[key] = None
            return None

        # Cluster words into horizontal y-lines (4.5 pt vertical tolerance)
        lines: list[list[Any]] = []
        for w in words:
            if lines and abs(w[1] - lines[-1][0][1]) < 4.5:
                lines[-1].append(w)
            else:
                lines.append([w])

        # Locate a table header row with >= 4 x-separated column cells
        hdr_idx: int | None = None
        hdr_cells: list[list[Any]] | None = None
        for idx, ln in enumerate(lines):
            s = sorted(ln, key=lambda x: x[0])
            cells: list[list[Any]] = [[s[0]]]
            for w in s[1:]:
                if w[0] - cells[-1][-1][2] >= 10.0:
                    cells.append([w])
                else:
                    cells[-1].append(w)
            row_txt = " ".join(w[4] for w in s)
            if len(cells) >= 4 and _BORDERLESS_HEADER_RE.search(row_txt):
                hdr_idx = idx
                hdr_cells = cells
                break

        if hdr_idx is None or hdr_cells is None:
            _BORDERLESS_TABLE_CACHE[key] = None
            return None

        col_centers = [(c[0][0] + c[-1][2]) / 2.0 for c in hdr_cells]
        bounds = (
            [-1e9]
            + [(col_centers[k] + col_centers[k + 1]) / 2.0 for k in range(len(col_centers) - 1)]
            + [1e9]
        )
        headers = [_normalize_table_cell(" ".join(w[4] for w in c)) for c in hdr_cells]

        # Identify numeric serial anchors in column 0 below header (exclude page footers)
        hdr_y = lines[hdr_idx][0][3]
        data_words = [
            w for ln in lines[hdr_idx + 1 :] for w in ln if w[1] > hdr_y - 2.0 and w[1] < 780.0
        ]
        anchors = sorted(
            [
                w
                for w in data_words
                if (w[0] + w[2]) / 2.0 < bounds[1] and re.fullmatch(r"\d{1,2}\.?", w[4])
            ],
            key=lambda w: w[1],
        )
        if len(anchors) < 2:
            _BORDERLESS_TABLE_CACHE[key] = None
            return None

        ybands = (
            [hdr_y]
            + [(anchors[k][1] + anchors[k + 1][1]) / 2.0 for k in range(len(anchors) - 1)]
            + [anchors[-1][1] + 55.0]
        )
        pipe_lines = ["| " + " | ".join(headers) + " |"]
        for r in range(len(anchors)):
            y0, y1 = ybands[r], ybands[r + 1]
            cols: list[list[str]] = [[] for _ in headers]
            row_words = sorted(
                [w for w in data_words if y0 <= w[1] < y1],
                key=lambda w: (w[1], w[0]),
            )
            for w in row_words:
                xc = (w[0] + w[2]) / 2.0
                ci = next(
                    (k for k in range(len(headers)) if bounds[k] <= xc < bounds[k + 1]),
                    len(headers) - 1,
                )
                cols[ci].append(w[4])
            cells = [_normalize_table_cell(" ".join(c)) for c in cols]
            if any(cells[1:]):
                pipe_lines.append("| " + " | ".join(cells) + " |")

        if len(pipe_lines) >= 3:
            result = f"[Structured Table | {pdf_path.name} p.{page_number}]\n" + "\n".join(
                pipe_lines
            )
    except Exception:
        result = None
    finally:
        doc.close()

    _BORDERLESS_TABLE_CACHE[key] = result
    return result


