"""
Corpus inspection script for PolicyQA-AI.

Runs the full ingestion pipeline and prints a summary of:
- Total documents, page counts, chunk counts
- Per-document metadata
- Edition groups
- Parsing errors
- Table extraction concerns

Output is local-only (not committed to the repository).
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import AppConfig
from src.ingestion import ingest_corpus
from src.metadata import build_metadata_registry, group_by_product, parse_uin
from src.chunking import chunk_corpus


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("inspect")

    corpus_dir = Path("corpus")
    if not corpus_dir.is_dir():
        log.error("Corpus directory not found: %s", corpus_dir)
        sys.exit(1)

    config = AppConfig(corpus_dir=corpus_dir)

    # ── Ingest ──
    print("=" * 70)
    print("CORPUS INSPECTION REPORT")
    print("=" * 70)

    pages = ingest_corpus(config)
    registry = build_metadata_registry(config, pages)
    chunks = chunk_corpus(pages, config)
    groups = group_by_product(registry)

    # ── Summary statistics ──
    doc_names = {p.pdf_filename for p in pages}
    page_counts = Counter(p.pdf_filename for p in pages)
    chunk_counts = Counter(c.pdf_filename for c in chunks)

    policies = [m for m in registry if m.doc_type == "policy"]
    regulations = [m for m in registry if m.doc_type == "regulation"]

    print(f"\nTotal unique documents: {len(doc_names)}")
    print(f"  Policies: {len(policies)}")
    print(f"  Regulations: {len(regulations)}")
    print(f"Total indexed pages: {len(pages)}")
    print(f"Total chunks: {len(chunks)}")

    # ── Per-document breakdown ──
    print("\n" + "-" * 70)
    print("PER-DOCUMENT DETAILS")
    print("-" * 70)

    for meta in registry:
        pdf = meta.pdf_filename
        npages = page_counts.get(pdf, 0)
        nchunks = chunk_counts.get(pdf, 0)

        print(f"\n📄 {pdf}")
        print(f"   Type: {meta.doc_type}")
        if meta.insurer:
            print(f"   Insurer: {meta.insurer}")
        if meta.product_name:
            print(f"   Product: {meta.product_name}")
        if meta.product_aliases:
            print(f"   Aliases: {', '.join(meta.product_aliases)}")
        if meta.uin:
            print(f"   UIN: {meta.uin}")
            parsed = parse_uin(meta.uin)
            if parsed:
                print(f"   UIN Version: {parsed.version}, Filing FY: {parsed.filing_fy}")
        if meta.edition:
            print(f"   Edition: {meta.edition}")
        if meta.regulatory_issue_date:
            print(f"   Regulatory issue date: {meta.regulatory_issue_date}")
        if meta.regulatory_effective_date:
            print(f"   Regulatory effective date: {meta.regulatory_effective_date}")
        print(f"   Pages indexed: {npages}")
        print(f"   Chunks: {nchunks}")
        if meta.provenance_notes:
            print(f"   Provenance:")
            for note in meta.provenance_notes:
                print(f"     - {note}")

    # ── Edition groups ──
    multi_edition = {k: v for k, v in groups.items() if len(v) > 1}
    if multi_edition:
        print("\n" + "-" * 70)
        print("MULTI-EDITION PRODUCT GROUPS")
        print("-" * 70)
        for key, editions in multi_edition.items():
            print(f"\n  Product: {key}")
            for e in editions:
                print(f"    - {e.pdf_filename} (edition={e.edition}, UIN={e.uin}, FY={e.filing_fy})")

    # ── Regulatory dates ──
    print("\n" + "-" * 70)
    print("REGULATORY DATES FOUND")
    print("-" * 70)
    for meta in regulations:
        print(f"\n  {meta.pdf_filename}")
        if meta.regulatory_issue_date:
            print(f"    Issue date: {meta.regulatory_issue_date}")
        if meta.regulatory_effective_date:
            print(f"    Effective date: {meta.regulatory_effective_date}")
        for note in meta.provenance_notes:
            print(f"    Provenance: {note}")

    # ── Table extraction concerns ──
    print("\n" + "-" * 70)
    print("TABLE EXTRACTION CONCERNS")
    print("-" * 70)
    print("""
  Known issues from corpus inspection:
  - CareHealth v1: Multi-column tables flattened (pages 13-15, 22-23, 31-39, 41-43)
    Headers displaced to page bottoms. Deductible illustration, health checkup
    test tables, cancellation refund tables affected.
  - CareHealth v2: Similar flattening issues with benefit tables.
  - GoDigit: Table of benefits and sum-insured slabs may have column misalignment.
  - HDFCERGO: Table structures in benefit schedules.
  - StarHealth Assure: Annexure tables (hospital lists, ombudsman offices).
  - StarHealth SuperStar: Room rent table, benefit tables.
  - IRDAI Gazette: Bilingual (Hindi+English) with complex formatting.

  Mitigation: Tables are kept as whole chunks when possible.
  Phase 2 may implement layout-aware PDF extraction for critical tables.
""")

    # ── Chunk size distribution ──
    print("-" * 70)
    print("CHUNK SIZE DISTRIBUTION")
    print("-" * 70)
    word_counts = [c.word_count for c in chunks]
    if word_counts:
        print(f"  Min words: {min(word_counts)}")
        print(f"  Max words: {max(word_counts)}")
        print(f"  Mean words: {sum(word_counts) / len(word_counts):.1f}")
        print(f"  Median words: {sorted(word_counts)[len(word_counts) // 2]}")

        # Histogram buckets
        buckets = [0, 50, 100, 150, 200, 250, 300, 400, 500]
        for i in range(len(buckets) - 1):
            count = sum(1 for w in word_counts if buckets[i] <= w < buckets[i + 1])
            print(f"  {buckets[i]:3d}–{buckets[i+1]:3d} words: {count:4d} chunks")
        over = sum(1 for w in word_counts if w >= buckets[-1])
        if over:
            print(f"  {buckets[-1]}+ words: {over:4d} chunks")

    # ── Missing or ambiguous metadata ──
    print("\n" + "-" * 70)
    print("MISSING OR AMBIGUOUS METADATA")
    print("-" * 70)
    for meta in registry:
        issues = []
        if not meta.insurer and meta.doc_type == "policy":
            issues.append("missing insurer")
        if not meta.product_name and meta.doc_type == "policy":
            issues.append("missing product name")
        if not meta.uin and meta.doc_type == "policy":
            issues.append("missing UIN")
        if meta.doc_type == "policy" and not meta.effective_date:
            issues.append("no exact effective date (filing FY only)")
        if issues:
            print(f"  {meta.pdf_filename}: {', '.join(issues)}")

    if not any(
        (not m.insurer and m.doc_type == "policy") or
        (not m.product_name and m.doc_type == "policy") or
        (not m.uin and m.doc_type == "policy")
        for m in registry
    ):
        print("  All policy documents have insurer, product name, and UIN.")
        print("  Note: No exact effective dates available for policies – only filing FY from UIN.")

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
