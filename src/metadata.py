"""
Document metadata extraction for PolicyQA-AI.

Derives ``DocumentMetadata`` from corpus filenames and document content.

**Corpus-specific metadata mapping** – derived from actual document
inspection and verified against the corpus.  Provenance notes document
exactly which signals informed each field.

UIN decoding
~~~~~~~~~~~~
A UIN like ``CHIHLIP23128V012223`` decomposes as:

- Company code (3 chars): ``CHI``
- Product-type code: ``HLIP`` (health individual policy) /
  ``HLGP`` (health group policy)
- Product sequence: ``23128``
- Version: ``V01`` → version 1
- Filing FY: ``2223`` → FY 2022-23

The assessment says: "the last four digits of a product's UIN give the
financial year it was filed, so a UIN ending V012223 is version 1,
filed in 2022-23".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .config import AppConfig
from .schemas import DocumentMetadata, PageRecord, _stable_id

logger = logging.getLogger(__name__)

# ── UIN parsing ─────────────────────────────────────────────────────

# Matches UIN patterns like CHIHLIP23128V012223 found in filenames and text
_UIN_RE = re.compile(r"([A-Z]{3}HL[A-Z]{2}\d{5}V\d{6})")

# Version + FY from the last 8 chars of a UIN (e.g. V012223)
_UIN_TAIL_RE = re.compile(r"V(\d{2})(\d{4})$")


@dataclass
class _ParsedUIN:
    """Parsed components of an IRDAI UIN."""

    uin: str
    company_code: str      # e.g. "CHI"
    product_type: str      # e.g. "HLIP"
    product_seq: str       # e.g. "23128"
    version: int           # e.g. 1
    fy_start: int          # e.g. 2022
    fy_end: int            # e.g. 2023
    filing_fy: str         # e.g. "2022-23"


def parse_uin(uin: str) -> _ParsedUIN | None:
    """
    Parse a UIN string into its components.

    Returns ``None`` if the string doesn't match the expected format.
    """
    uin = uin.strip().upper()
    if len(uin) < 19:
        return None

    tail_match = _UIN_TAIL_RE.search(uin)
    if not tail_match:
        return None

    version = int(tail_match.group(1))
    fy_digits = tail_match.group(2)  # e.g. "2223"
    fy_start_short = int(fy_digits[:2])  # 22
    fy_end_short = int(fy_digits[2:])    # 23

    # Convert to full years
    fy_start = 2000 + fy_start_short
    fy_end = 2000 + fy_end_short
    filing_fy = f"{fy_start}-{fy_end_short:02d}"

    # Company code (first 3 chars)
    company_code = uin[:3]
    # Product type (chars 3-7)
    product_type = uin[3:7]
    # Product sequence (chars 7-12)
    product_seq = uin[7:12]

    return _ParsedUIN(
        uin=uin,
        company_code=company_code,
        product_type=product_type,
        product_seq=product_seq,
        version=version,
        fy_start=fy_start,
        fy_end=fy_end,
        filing_fy=filing_fy,
    )


def extract_uin_from_filename(filename: str) -> str | None:
    """Extract UIN from a corpus filename."""
    m = _UIN_RE.search(filename)
    return m.group(1) if m else None


# ── Edition / version from filename ─────────────────────────────────

_EDITION_RE = re.compile(r"_v(\d+)_", re.IGNORECASE)


def extract_edition_from_filename(filename: str) -> str | None:
    """Extract edition label (e.g. 'v1', 'v2') from filename."""
    m = _EDITION_RE.search(filename)
    return f"v{m.group(1)}" if m else None


# ── Corpus-specific metadata ────────────────────────────────────────
#
# Derived from actual document inspection (see workflow output).
# Each entry documents exactly where its values come from.
#
# This mapping uses PDF filename stems as keys.

_CORPUS_METADATA: dict[str, dict] = {
    "CareHealth_CareSupreme_policy-wording_v1_CHIHLIP23128V012223": {
        "doc_type": "policy",
        "insurer": "Care Health Insurance Limited",
        "product_name": "Care Supreme",
        "product_aliases": ["Care Supreme"],
        "provenance_notes": [
            "Insurer from page 2: 'Care Health Insurance Limited'",
            "Product from header: 'Care Supreme- CHIHLIP23128V012223'",
            "Version stamp page 44: 'Ver:Nov/22/AP'",
            "UIN from page 44: 'UIN:CHIHLIP23128V012223'",
        ],
    },
    "CareHealth_CareSupreme_policy-wording_v2_CHIHLIP25047V022425": {
        "doc_type": "policy",
        "insurer": "Care Health Insurance Limited",
        "product_name": "Care Supreme",
        "product_aliases": ["Care Supreme"],
        "provenance_notes": [
            "Insurer from page 2: 'Care Health Insurance Limited'",
            "Product from header: 'Care Supreme'",
            "UIN from page 2: 'UIN: CHIHLIP25047V022425'",
        ],
    },
    "GoDigit_SupremeCare_policy-wording_GODHLGP24055V012324": {
        "doc_type": "policy",
        "insurer": "Go Digit General Insurance Ltd.",
        "product_name": "Digit Supreme Care",
        "product_aliases": ["Digit Supreme Care", "Supreme Care"],
        "provenance_notes": [
            "Insurer from page 1: 'Go Digit General Insurance Ltd.'",
            "Product from page 1: 'Digit Supreme Care Policy'",
            "UIN from page 1 title: 'GODHLGP24055V012324'",
        ],
    },
    "HDFCERGO_myOptimaSecure_policy-wording_HDFHLIP25041V062425": {
        "doc_type": "policy",
        "insurer": "HDFC ERGO General Insurance Company Limited",
        "product_name": "my:health Optima Secure",
        "product_aliases": ["my:health Optima Secure", "myOptima Secure", "Optima Secure"],
        "provenance_notes": [
            "Insurer from page 1: 'HDFC ERGO General Insurance Company Limited'",
            "Product from header: 'my: Optima' (extracted artefact for 'my:health Optima Secure')",
            "UIN from header: 'HDFHLIP25041V062425'",
        ],
    },
    "IRDAI_Insurance-Products-Regulations-2024_Gazette": {
        "doc_type": "regulation",
        "insurer": None,
        "product_name": None,
        "product_aliases": [],
        "regulatory_issue_date": "2024-03-22",
        "regulatory_effective_date": "2024-04-01",
        "provenance_notes": [
            "Published: 'NEW DELHI, FRIDAY, MARCH 22, 2024' (page 1 & page 21)",
            "Effective: page 1 (Hindi) & page 21 (English): 'come into force from the date of its "
            "publication in the Official Gazette or 1st April, 2024, whichever is later'",
            "Title: 'IRDAI (Insurance Products) Regulations, 2024' (page 21)",
        ],
    },
    "IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29": {
        "doc_type": "regulation",
        "insurer": None,
        "product_name": None,
        "product_aliases": [],
        "regulatory_issue_date": "2024-05-29",
        "regulatory_effective_date": "2024-05-29",
        "provenance_notes": [
            "Issue date from page 2: 'Date: 29.05.2024' (digital signature)",
            "General effective date from page 4: 'shall come into force with immediate effect "
            "except for provisions where specific effective date is mentioned'",
            "Existing product compliance deadline from page 4: 'modified on or before 30.09.2024'",
            "Cashless 1-hour / discharge 3-hour procedures deadline from page 9: 'not later than 31st July, 2024'",
            "Reference: 'IRDAI/HLT/CIR/PRO/84/5/2024' (page 2)",
        ],
    },
    "NivaBupa_ReAssure2.0_policy-wording_v1_NBHHLIP23169V012223": {
        "doc_type": "policy",
        "insurer": "Niva Bupa Health Insurance Company Limited",
        "product_name": "ReAssure 2.0",
        "product_aliases": ["ReAssure 2.0"],
        "provenance_notes": [
            "Product from page 1: 'Product Name: ReAssure 2.0'",
            "UIN from page 1: 'Product UIN: NBHHLIP23169V012223'",
            "Insurer from document context – Niva Bupa",
        ],
    },
    "NivaBupa_ReAssure2.0_policy-wording_v2_NBHHLIP26042V022526": {
        "doc_type": "policy",
        "insurer": "Niva Bupa Health Insurance Company Limited",
        "product_name": "ReAssure 2.0",
        "product_aliases": ["ReAssure 2.0"],
        "provenance_notes": [
            "Product from page 1: 'Product Name: ReAssure 2.0'",
            "UIN from page 1: 'Product UIN: NBHHLIP26042V022526'",
            "Insurer from document context – Niva Bupa",
        ],
    },
    "StarHealth_Assure_policy-wording_SHAHLIP23131V022223": {
        "doc_type": "policy",
        "insurer": "Star Health and Allied Insurance Company Limited",
        "product_name": "Star Health Assure Insurance Policy",
        "product_aliases": ["Star Health Assure", "Star Assure"],
        "provenance_notes": [
            "Product from page 1: 'Star Health Assure Insurance Policy'",
            "UIN from page 1: 'Unique Identification No.: SHAHLIP23131V022223'",
            "Version from page 1: 'POL / SHA / V.2 / 2022'",
            "Insurer from page 1: 'STAR HEALTH AND ALLIED INSURANCE COMPANY LIMITED'",
        ],
    },
    "StarHealth_SuperStar_policy-wording_SHAHLIP25036V012425": {
        "doc_type": "policy",
        "insurer": "Star Health and Allied Insurance Company Limited",
        "product_name": "Super Star",
        "product_aliases": ["Star Health Super Star", "Star Super Star", "Super Star", "SuperStar"],
        "provenance_notes": [
            "Product from page 1 header: 'SUPER STAR'",
            "UIN from page 1: 'UIN : SHAHLIP25036V012425'",
            "Version from page 1: 'POL / SS / V.1 / 2024'",
            "Insurer from document context – Star Health",
        ],
    },
}


# ── Main metadata builder ───────────────────────────────────────────


def build_metadata_registry(
    config: AppConfig,
    pages: Sequence[PageRecord] | None = None,
) -> list[DocumentMetadata]:
    """
    Build metadata for every PDF in the corpus.

    Combines:
    1. Filename-derived signals (UIN, edition, PDF/TXT names).
    2. Corpus-specific metadata mapping (verified from document inspection).
    3. UIN-parsed fields (version, filing FY).

    Does NOT invent effective dates from filing FY.
    """
    pdf_dir = config.pdf_dir
    pdf_files = sorted(p.name for p in pdf_dir.iterdir() if p.suffix.lower() == ".pdf")

    registry: list[DocumentMetadata] = []

    for pdf_name in pdf_files:
        stem = Path(pdf_name).stem
        doc_id = _stable_id(pdf_name)
        txt_name = stem + ".txt"
        txt_exists = (config.text_dir / txt_name).is_file()

        # Start with filename-derived fields
        uin = extract_uin_from_filename(pdf_name)
        edition = extract_edition_from_filename(pdf_name)

        # Parse UIN for version/FY
        parsed = parse_uin(uin) if uin else None

        # Look up corpus-specific metadata
        corpus_meta = _CORPUS_METADATA.get(stem, {})

        meta = DocumentMetadata(
            doc_id=doc_id,
            pdf_filename=pdf_name,
            txt_filename=txt_name if txt_exists else None,
            doc_type=corpus_meta.get("doc_type", "policy"),
            insurer=corpus_meta.get("insurer"),
            product_name=corpus_meta.get("product_name"),
            product_aliases=corpus_meta.get("product_aliases", []),
            uin=uin,
            edition=edition,
            uin_version=parsed.version if parsed else None,
            filing_fy=parsed.filing_fy if parsed else None,
            regulatory_issue_date=corpus_meta.get("regulatory_issue_date"),
            regulatory_effective_date=corpus_meta.get("regulatory_effective_date"),
            provenance_notes=corpus_meta.get("provenance_notes", []),
        )

        # Add metadata source pages if we have page data
        if pages and meta.uin:
            for p in pages:
                if p.pdf_filename == pdf_name and meta.uin in p.raw_text:
                    if p.page_number not in meta.metadata_source_pages:
                        meta.metadata_source_pages.append(p.page_number)

        registry.append(meta)
        logger.info(
            "Metadata: %s → %s (%s) UIN=%s edition=%s FY=%s",
            pdf_name,
            meta.product_name or meta.doc_type,
            meta.insurer or "IRDAI",
            meta.uin or "N/A",
            meta.edition or "N/A",
            meta.filing_fy or "N/A",
        )

    return registry


# ── Edition grouping ────────────────────────────────────────────────


def group_by_product(
    registry: list[DocumentMetadata],
) -> dict[str, list[DocumentMetadata]]:
    """
    Group documents by product, keeping editions distinct.

    Groups on (insurer, product_name) for policies.
    Regulatory documents get their own group.
    """
    groups: dict[str, list[DocumentMetadata]] = {}

    for meta in registry:
        if meta.doc_type == "regulation":
            key = meta.pdf_filename
        else:
            key = f"{meta.insurer}|{meta.product_name}"
        groups.setdefault(key, []).append(meta)

    return groups
