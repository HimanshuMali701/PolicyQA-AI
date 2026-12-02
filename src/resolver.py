"""
Deterministic policy, edition, and regulatory context resolver (Phase 3).

Implements the authoritative assessment rules:
1. A customer is covered by the edition of their product in use when they
   bought or last renewed their policy.
2. Where an IRDAI regulation and policy wording disagree, the regulation
   applies from the policy's first renewal after the regulation took effect.
3. The last four digits of a product's UIN identify its filing financial year.
4. Assume all questions are asked on 1 December 2026.

Produces a structured ``RetrievalPlan`` and orchestrates multi-group
retrieval using Phase 2's ``HybridRetriever`` and ``RetrievalFilter``.
"""

from __future__ import annotations

import calendar
import logging
import re
import time
from datetime import date, datetime
from typing import Any, Sequence

from .config import AppConfig, REFERENCE_DATE
from .metadata import parse_uin
from .retriever import HybridRetriever, RetrievalFilter, _token_jaccard
from .schemas import (
    DocumentMetadata,
    ExtractedContext,
    QuestionRecord,
    RetrievalGroup,
    RetrievalPlan,
    RetrievedPassage,
    TraceRecord,
)

logger = logging.getLogger(__name__)

# ── Verified regulatory rule registry ───────────────────────────────
# Derived directly from the two supplied IRDAI regulatory documents.

REGULATORY_RULES: dict[str, dict[str, Any]] = {
    "IRDAI_Insurance-Products-Regulations-2024_Gazette.pdf": {
        "short_name": "IRDAI (Insurance Products) Regulations, 2024",
        "issue_date": "2024-03-22",
        "effective_date": "2024-04-01",
        "provenance": "Official Gazette Extraordinary, page 1 (Hindi) & page 21 (English): published 22 March 2024; effective 1 April 2024.",
        "clause_deadlines": {},
    },
    "IRDAI_Master-Circular-Health-Insurance-Business_2024-05-29.pdf": {
        "short_name": "IRDAI Master Circular on Health Insurance Business",
        "issue_date": "2024-05-29",
        "effective_date": "2024-05-29",
        "provenance": "Page 2: Date 29.05.2024; Page 4: immediate effect except where specific effective date is mentioned; existing products modified on or before 30.09.2024.",
        "clause_deadlines": {
            "cashless_1h_discharge_3h": {
                "effective_date": "2024-07-31",
                "provenance": "Page 9, Clause 15(b) & 16: procedures in place immediately and not later than 31st July, 2024.",
            },
            "existing_product_modification": {
                "effective_date": "2024-09-30",
                "provenance": "Page 4, Effective date (2): existing non-compliant products modified on or before 30.09.2024.",
            },
        },
    },
}

# ── Regexes for deterministic context extraction ────────────────────

_UIN_IN_TEXT_RE = re.compile(r"\b([A-Z]{3}HL[A-Z]{2}\d{5}V\d{6})\b", re.IGNORECASE)
_EDITION_IN_TEXT_RE = re.compile(
    r"\b(?:edition|version|ver\.?)\s*[:#-]?\s*v?([1-9]\d*)\b|\b(v[1-9]\d*)\b",
    re.IGNORECASE,
)
_TENURE_RE = re.compile(
    r"\b(\d+|two|three|four|five)\s*-?\s*year\s+(?:policy|plan|tenure|term|cover)\b",
    re.IGNORECASE,
)
_ANNUAL_RENEWAL_RE = re.compile(
    r"\b(?:annual\s+renewal|renewed\s+annually|yearly\s+renewal|renews\s+every\s+year)\b",
    re.IGNORECASE,
)
_SUM_INSURED_RE = re.compile(
    r"(?:(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|lac|lacs|lakhs|crore|cr|k))?)"
    r"|(?:\b\d+(?:\.\d+)?\s*(?:lakh|lac|lacs|lakhs|crore|cr)\b)",
    re.IGNORECASE,
)

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DATE_PHRASE_RE = re.compile(
    r"(?P<iso>\b\d{4}-\d{2}-\d{2}\b)"
    r"|(?P<dmy>\b\d{1,2}[./-]\d{1,2}[./-]\d{4}\b)"
    r"|(?P<dmy_word>\b\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*\d{4}\b)"
    r"|(?P<mdy_word>\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+"
    r"\d{1,2}(?:st|nd|rd|th)?\s*,?\s*\d{4}\b)"
    r"|(?P<my_word>\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*\d{4}\b)"
    r"|(?P<year_only>\b20[12]\d\b)",
    re.IGNORECASE,
)

_PURCHASE_ANCHOR_RE = re.compile(
    r"\b(?:bought|purchased|purchase|commenced|commencement|inception|taken|started|issued)\b",
    re.IGNORECASE,
)
_RENEWAL_ANCHOR_RE = re.compile(
    r"\b(?:last\s+renewed|renewed|renewal)\b",
    re.IGNORECASE,
)

_ADDON_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Safeguard+", re.compile(r"\bsafeguard\s*\+", re.IGNORECASE)),
    ("Safeguard", re.compile(r"\bsafeguard\b(?!\s*\+)", re.IGNORECASE)),
    ("Room Rent Modification", re.compile(r"\broom\s+rent\s+modification\b", re.IGNORECASE)),
    ("Smart Select", re.compile(r"\bsmart\s+select\b", re.IGNORECASE)),
    ("PED Wait Period Modification", re.compile(r"\bped\s+wait(?:ing)?\s+period\s+modification\b", re.IGNORECASE)),
    ("Named Ailment Wait Period Modification", re.compile(r"\bnamed\s+ailment\s+wait(?:ing)?\s+period\s+modification\b", re.IGNORECASE)),
    ("Instant Cover", re.compile(r"\binstant\s+cover\b", re.IGNORECASE)),
    ("Plus Benefit", re.compile(r"\bplus\s+benefit\b", re.IGNORECASE)),
    ("Cumulative Bonus Super", re.compile(r"\bcumulative\s+bonus\s+super\b", re.IGNORECASE)),
    ("Air Ambulance", re.compile(r"\bair\s+ambulance\b", re.IGNORECASE)),
    ("Maternity Cover", re.compile(r"\bmaternity(?:\s+cover)?\b", re.IGNORECASE)),
    ("Consumables Cover", re.compile(r"\bconsumables(?:\s+cover)?\b", re.IGNORECASE)),
    ("ReAssure+", re.compile(r"\breassure\s*\+", re.IGNORECASE)),
    ("Booster+", re.compile(r"\bbooster\s*\+", re.IGNORECASE)),
]

# Regulatory & legal topic signals (general, not tied to practice question IDs)
_REGULATORY_EXPLICIT_RE = re.compile(
    r"\b(?:irdai|master\s+circular|gazette|regulation|regulatory|circular)\b",
    re.IGNORECASE,
)
_REGULATORY_TOPIC_RE = re.compile(
    r"\b(?:free\s*look|cashless|authori[sz]ation|discharge\s+approval|moratorium|"
    r"portability|migration|ombudsman|grievance|grace\s+period|pre-?existing|"
    r"waiting\s+period|repudiat|settlement|cancel(?:lation)?|refund)\b",
    re.IGNORECASE,
)
_CASHLESS_TIMELINE_RE = re.compile(
    r"\b(?:cashless|pre-?authori[sz]ation|discharge)\b", re.IGNORECASE
)
_COMPARISON_RE = re.compile(
    r"\b(?:compare|comparison|difference|differ|versus|vs\.?|between|both\s+editions|v1\s+and\s+v2|older\s+and\s+newer)\b",
    re.IGNORECASE,
)

# Known non-corpus products / insurers to prevent unsafe fallback substitution
_NON_CORPUS_ENTITIES: list[tuple[str, re.Pattern[str]]] = [
    ("Optima Restore", re.compile(r"\boptima\s+restore\b", re.IGNORECASE)),
    ("HDFC ERGO Energy", re.compile(r"\bhdfc\s+ergo\s+energy\b", re.IGNORECASE)),
    ("ICICI Lombard", re.compile(r"\bicici\s+lombard\b", re.IGNORECASE)),
    ("Bajaj Allianz", re.compile(r"\bbajaj\s+allianz\b", re.IGNORECASE)),
    ("Acko Health", re.compile(r"\backo\b", re.IGNORECASE)),
    ("Aditya Birla Activ", re.compile(r"\baditya\s+birla\b|\bactiv\s+health\b", re.IGNORECASE)),
    ("ManipalCigna", re.compile(r"\bmanipal\s*cigna\b", re.IGNORECASE)),
    ("SBI General", re.compile(r"\bsbi\s+general\b", re.IGNORECASE)),
    ("Tata AIG", re.compile(r"\btata\s+aig\b", re.IGNORECASE)),
    ("New India Assurance", re.compile(r"\bnew\s+india\s+assurance\b", re.IGNORECASE)),
]


# ── Date & FY helpers ───────────────────────────────────────────────


def parse_date_with_precision(raw: str | None) -> tuple[date, date, str] | None:
    """
    Parse common date string formats into ``(range_start, range_end, precision)``.

    ``precision`` is ``'day'``, ``'month'``, or ``'year'``.
    """
    if not raw or not isinstance(raw, str):
        return None
    s = re.sub(r"\s+", " ", raw.strip())

    # ISO YYYY-MM-DD
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            dt = datetime.strptime(s, "%Y-%m-%d").date()
            return dt, dt, "day"
        except ValueError:
            return None

    # DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY
    m_dmy = re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d{4})", s)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        try:
            dt = date(y, mo, d)
            return dt, dt, "day"
        except ValueError:
            return None

    # "15 March 2024" or "15th March, 2024"
    m_word = re.fullmatch(
        r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s*,?\s*(\d{4})", s
    )
    if m_word:
        d = int(m_word.group(1))
        mo = _MONTHS.get(m_word.group(2).lower())
        y = int(m_word.group(3))
        if mo:
            try:
                dt = date(y, mo, d)
                return dt, dt, "day"
            except ValueError:
                return None

    # "March 15, 2024"
    m_mdy = re.fullmatch(
        r"([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})", s
    )
    if m_mdy:
        mo = _MONTHS.get(m_mdy.group(1).lower())
        d = int(m_mdy.group(2))
        y = int(m_mdy.group(3))
        if mo:
            try:
                dt = date(y, mo, d)
                return dt, dt, "day"
            except ValueError:
                return None

    # "June 2025" / "Mar, 2024" -> full month range
    m_my = re.fullmatch(r"([A-Za-z]+)\s*,?\s*(\d{4})", s)
    if m_my:
        mo = _MONTHS.get(m_my.group(1).lower())
        y = int(m_my.group(2))
        if mo:
            last_day = calendar.monthrange(y, mo)[1]
            return date(y, mo, 1), date(y, mo, last_day), "month"

    # Year-only "2024" -> full year range
    m_y = re.fullmatch(r"(20[12]\d)", s)
    if m_y:
        y = int(m_y.group(1))
        return date(y, 1, 1), date(y, 12, 31), "year"

    return None


def parse_date_string(raw: str | None) -> date | None:
    """Parse common date string formats into a ``datetime.date`` (range start)."""
    res = parse_date_with_precision(raw)
    return res[0] if res else None


def filing_fy_interval(filing_fy: str | None) -> tuple[date, date] | None:
    """
    Convert a filing financial year (e.g. ``'2022-23'``) into
    ``(date(2022, 4, 1), date(2023, 3, 31))``.
    """
    if not filing_fy:
        return None
    m = re.fullmatch(r"(\d{4})-(\d{2})", filing_fy.strip())
    if not m:
        return None
    start_year = int(m.group(1))
    end_short = int(m.group(2))
    end_year = (start_year // 100) * 100 + end_short
    if end_year < start_year:
        end_year += 100
    return date(start_year, 4, 1), date(end_year, 3, 31)


def _normalize_text(s: str) -> str:
    """Lowercase and collapse punctuation/whitespace for normalized matching."""
    s = s.lower()
    s = re.sub(r"[:_\-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ── 1. Question context extraction ──────────────────────────────────


def extract_question_context(question: QuestionRecord) -> ExtractedContext:
    """
    Deterministically extract customer & policy context from structured
    ``question.extra`` fields and ``question.question`` text.

    Never reads reference answers or citations.
    Detects contradictions between structured fields and question text.
    """
    q_text = question.question or ""
    extra = question.extra or {}
    contradictions: list[str] = []

    # --- Structured fields ---
    struct_insurer = _clean_str(extra.get("insurer"))
    struct_product = _clean_str(extra.get("product") or extra.get("product_name"))
    struct_uin = _clean_str(extra.get("uin"))
    if struct_uin:
        struct_uin = struct_uin.upper()

    struct_edition = _clean_str(extra.get("edition") or extra.get("version"))
    if struct_edition:
        m_ed = re.search(r"(\d+)", struct_edition)
        struct_edition = f"v{m_ed.group(1)}" if m_ed else struct_edition.lower()

    struct_purchase_raw = _clean_str(
        extra.get("purchase_date")
        or extra.get("bought_date")
        or extra.get("policy_start_date")
        or extra.get("commencement_date")
    )
    struct_renewal_raw = _clean_str(
        extra.get("last_renewal_date") or extra.get("renewal_date")
    )
    struct_purchase_parsed = parse_date_with_precision(struct_purchase_raw)
    struct_renewal_parsed = parse_date_with_precision(struct_renewal_raw)
    struct_purchase_dt = struct_purchase_parsed[0] if struct_purchase_parsed else None
    struct_renewal_dt = struct_renewal_parsed[0] if struct_renewal_parsed else None

    # --- Text extraction ---
    text_uin_m = _UIN_IN_TEXT_RE.search(q_text)
    text_uin = text_uin_m.group(1).upper() if text_uin_m else None

    text_edition: str | None = None
    ed_m = _EDITION_IN_TEXT_RE.search(q_text)
    if ed_m:
        num = ed_m.group(1) or ed_m.group(2)
        if num:
            num_digits = re.sub(r"\D", "", num)
            if num_digits:
                text_edition = f"v{num_digits}"

    # Extract anchored dates from text (preserving precision)
    text_purchase_parsed: tuple[date, date, str] | None = None
    text_renewal_parsed: tuple[date, date, str] | None = None
    for m_date in _DATE_PHRASE_RE.finditer(q_text):
        parsed_tuple = parse_date_with_precision(m_date.group(0))
        if not parsed_tuple:
            continue
        window_before = q_text[max(0, m_date.start() - 45) : m_date.start()]
        if _RENEWAL_ANCHOR_RE.search(window_before):
            text_renewal_parsed = parsed_tuple
        elif _PURCHASE_ANCHOR_RE.search(window_before):
            text_purchase_parsed = parsed_tuple

    text_purchase_dt = text_purchase_parsed[0] if text_purchase_parsed else None
    text_renewal_dt = text_renewal_parsed[0] if text_renewal_parsed else None

    # Contradiction checks
    if struct_uin and text_uin and struct_uin != text_uin:
        contradictions.append(
            f"Structured UIN ({struct_uin}) conflicts with question text UIN ({text_uin})."
        )
    if struct_edition and text_edition and struct_edition != text_edition:
        contradictions.append(
            f"Structured edition ({struct_edition}) conflicts with question text edition ({text_edition})."
        )
    if struct_purchase_dt and text_purchase_dt and struct_purchase_dt != text_purchase_dt:
        contradictions.append(
            f"Structured purchase date ({struct_purchase_dt.isoformat()}) conflicts with text ({text_purchase_dt.isoformat()})."
        )
    if struct_renewal_dt and text_renewal_dt and struct_renewal_dt != text_renewal_dt:
        contradictions.append(
            f"Structured renewal date ({struct_renewal_dt.isoformat()}) conflicts with text ({text_renewal_dt.isoformat()})."
        )

    final_purchase_parsed = struct_purchase_parsed or text_purchase_parsed
    final_renewal_parsed = struct_renewal_parsed or text_renewal_parsed

    final_uin = struct_uin or text_uin
    final_edition = struct_edition or text_edition
    final_purchase_dt = final_purchase_parsed[0] if final_purchase_parsed else None
    final_renewal_dt = final_renewal_parsed[0] if final_renewal_parsed else None
    purchase_prec = final_purchase_parsed[2] if final_purchase_parsed else None
    renewal_prec = final_renewal_parsed[2] if final_renewal_parsed else None

    if final_purchase_dt and final_renewal_dt and final_renewal_dt < final_purchase_dt:
        contradictions.append(
            f"Last renewal date ({final_renewal_dt.isoformat()}) precedes purchase date ({final_purchase_dt.isoformat()})."
        )

    # Tenure & renewal frequency (only if explicitly stated)
    tenure_years: int | None = None
    raw_tenure = extra.get("policy_tenure_years") or extra.get("tenure")
    if isinstance(raw_tenure, int):
        tenure_years = raw_tenure
    elif isinstance(raw_tenure, str) and raw_tenure.strip().isdigit():
        tenure_years = int(raw_tenure.strip())
    else:
        tm = _TENURE_RE.search(q_text)
        if tm:
            word_map = {"two": 2, "three": 3, "four": 4, "five": 5}
            val = tm.group(1).lower()
            tenure_years = word_map.get(val, int(val) if val.isdigit() else None)

    renewal_freq = _clean_str(extra.get("renewal_frequency"))
    if not renewal_freq and _ANNUAL_RENEWAL_RE.search(q_text):
        renewal_freq = "annual"

    # Sum insured
    sum_insured = _clean_str(extra.get("sum_insured"))
    if not sum_insured:
        si_m = _SUM_INSURED_RE.search(q_text)
        if si_m:
            sum_insured = si_m.group(0).strip()

    # Add-ons
    addons: list[str] = []
    raw_addons = extra.get("addons") or extra.get("add_ons") or extra.get("addon") or extra.get("add_on")
    if isinstance(raw_addons, str) and raw_addons.strip():
        addons.append(raw_addons.strip())
    elif isinstance(raw_addons, list):
        addons.extend(str(a).strip() for a in raw_addons if str(a).strip())

    for addon_name, pat in _ADDON_PATTERNS:
        if pat.search(q_text) and addon_name not in addons:
            addons.append(addon_name)

    return ExtractedContext(
        insurer=struct_insurer,
        product_query=struct_product,
        explicit_uin=final_uin,
        explicit_edition=final_edition,
        purchase_date=final_purchase_dt.isoformat() if final_purchase_dt else None,
        last_renewal_date=final_renewal_dt.isoformat() if final_renewal_dt else None,
        purchase_date_precision=purchase_prec,
        last_renewal_date_precision=renewal_prec,
        policy_tenure_years=tenure_years,
        renewal_frequency=renewal_freq,
        sum_insured=sum_insured,
        addons=addons,
        contradictions=contradictions,
        raw_extra=dict(extra),
    )


def _clean_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


# ── 2. Product and insurer resolution ───────────────────────────────


def _insurer_short_patterns(insurer_name: str) -> list[str]:
    """Derive safe insurer match phrases from a full insurer name."""
    low = insurer_name.lower()
    patterns: list[str] = [low]
    if "care health" in low:
        patterns.append("care health")
    elif "go digit" in low:
        patterns.extend(["go digit", "godigit"])
    elif "hdfc ergo" in low:
        patterns.extend(["hdfc ergo", "hdfc"])
    elif "niva bupa" in low:
        patterns.append("niva bupa")
    elif "star health" in low:
        patterns.append("star health")
    return patterns


def _phrase_in_text(phrase: str, text_norm: str) -> bool:
    """Word-boundary match so 'assure' never matches 'reassure'."""
    p_norm = _normalize_text(phrase)
    if not p_norm:
        return False
    # Allow optional spaces around punctuation/digits (e.g. myoptima vs my optima)
    pat = r"(?<![a-z0-9])" + re.escape(p_norm) + r"(?![a-z0-9])"
    return bool(re.search(pat, text_norm))


def resolve_products(
    ctx: ExtractedContext,
    question_text: str,
    registry: Sequence[DocumentMetadata],
) -> tuple[str, list[str], list[DocumentMetadata], list[str], list[str]]:
    """
    Resolve candidate products and their ``DocumentMetadata`` entries.

    Returns:
        ``(product_status, resolved_product_keys, candidate_docs, reasons, uncertainties)``
    where ``product_status`` is one of:
        ``identified | ambiguous | absent_from_corpus | unspecified``
    """
    policies = [m for m in registry if m.doc_type == "policy"]
    reasons: list[str] = []
    uncertainties: list[str] = []

    # 1. Exact UIN match
    if ctx.explicit_uin:
        uin_matches = [m for m in policies if (m.uin or "").upper() == ctx.explicit_uin]
        if uin_matches:
            prod_keys = sorted({f"{m.insurer}|{m.product_name}" for m in uin_matches})
            reasons.append(f"Matched exact UIN {ctx.explicit_uin}.")
            return "identified", prod_keys, uin_matches, reasons, uncertainties
        reasons.append(f"Explicit UIN {ctx.explicit_uin} is not present in corpus.")
        uncertainties.append(f"UIN {ctx.explicit_uin} not found in supplied corpus.")
        return "absent_from_corpus", [], [], reasons, uncertainties

    # Group policies by (insurer, product_name)
    product_groups: dict[str, list[DocumentMetadata]] = {}
    for m in policies:
        key = f"{m.insurer}|{m.product_name}"
        product_groups.setdefault(key, []).append(m)

    # Check explicit non-corpus product names in text or structured product field
    combined_search = f"{ctx.product_query or ''} {question_text}".strip()
    for non_name, non_pat in _NON_CORPUS_ENTITIES:
        if non_pat.search(combined_search):
            # Make sure it's not also naming a valid corpus product
            reasons.append(f"Detected non-corpus product/insurer '{non_name}'.")
            uncertainties.append(f"'{non_name}' is not present in the supplied corpus.")
            return "absent_from_corpus", [], [], reasons, uncertainties

    # Helper to match a search string against product_groups
    def _match_products_in(text: str) -> list[tuple[int, str]]:
        t_norm = _normalize_text(text)
        t_compact = re.sub(r"\s+", "", t_norm)
        hits: dict[str, int] = {}  # product_key -> best priority (lower=better)

        for key, docs in product_groups.items():
            rep = docs[0]
            prod_name = rep.product_name or ""
            aliases = list(rep.product_aliases or [])
            insurer = rep.insurer or ""

            # Priority 2: Exact normalized product name
            if _phrase_in_text(prod_name, t_norm):
                hits[key] = min(hits.get(key, 99), 2)
                continue

            # Priority 3: Insurer-qualified product alias
            ins_present = any(_phrase_in_text(ip, t_norm) for ip in _insurer_short_patterns(insurer))
            matched_alias = False
            for al in sorted(aliases, key=len, reverse=True):
                if _phrase_in_text(al, t_norm):
                    prio = 3 if ins_present else 4
                    hits[key] = min(hits.get(key, 99), prio)
                    matched_alias = True
                    break
            if matched_alias:
                continue

            # Priority 5: Conservative compact match (e.g. "myOptimaSecure", "ReAssure2.0")
            for al in [prod_name] + aliases:
                al_compact = re.sub(r"[^a-z0-9]", "", al.lower())
                if len(al_compact) >= 8 and al_compact in t_compact:
                    hits[key] = min(hits.get(key, 99), 5)
                    break

        # Disambiguate "Care Supreme" vs "Digit Supreme Care":
        # If both matched only via "Supreme Care", prefer Go Digit unless "Care Supreme" is present
        care_key = next((k for k in hits if "Care Supreme" in k), None)
        digit_key = next((k for k in hits if "Digit Supreme Care" in k), None)
        if care_key and digit_key:
            if _phrase_in_text("care supreme", t_norm) and not _phrase_in_text("digit supreme care", t_norm):
                hits.pop(digit_key, None)
            elif _phrase_in_text("digit supreme care", t_norm) and not _phrase_in_text("care supreme", t_norm):
                hits.pop(care_key, None)

        return sorted((prio, k) for k, prio in hits.items())

    # Check structured product field first, then question text
    struct_hits = _match_products_in(ctx.product_query) if ctx.product_query else []
    text_hits = _match_products_in(question_text)

    if ctx.product_query and not struct_hits:
        reasons.append(f"Structured product '{ctx.product_query}' did not match any corpus product.")
        uncertainties.append(f"Product '{ctx.product_query}' is absent from the supplied corpus.")
        return "absent_from_corpus", [], [], reasons, uncertainties

    if struct_hits and text_hits:
        struct_keys = {k for _, k in struct_hits}
        text_keys = {k for _, k in text_hits}
        if struct_keys != text_keys and not struct_keys.issubset(text_keys):
            ctx.contradictions.append(
                f"Structured product ({sorted(struct_keys)}) differs from question text ({sorted(text_keys)})."
            )

    matched = struct_hits or text_hits
    if matched:
        matched_keys = [k for _, k in matched]
        candidate_docs = [m for k in matched_keys for m in product_groups[k]]
        reasons.append(f"Resolved product(s): {', '.join(matched_keys)}.")
        return "identified", matched_keys, candidate_docs, reasons, uncertainties

    # Check insurer-only mention (do NOT arbitrarily pick one product)
    mentioned_insurer = ctx.insurer or ""
    insurer_candidates: list[str] = []
    search_ins_norm = _normalize_text(f"{mentioned_insurer} {question_text}")
    for key, docs in product_groups.items():
        ins = docs[0].insurer or ""
        if any(_phrase_in_text(ip, search_ins_norm) for ip in _insurer_short_patterns(ins)):
            insurer_candidates.append(key)

    if insurer_candidates:
        candidate_docs = [m for k in insurer_candidates for m in product_groups[k]]
        reasons.append(
            f"Insurer mentioned without unambiguous product name; retaining candidates: {', '.join(insurer_candidates)}."
        )
        uncertainties.append(
            "Only the insurer was identified; specific product is ambiguous."
        )
        return "ambiguous", insurer_candidates, candidate_docs, reasons, uncertainties

    # Generic check: capitalized named plan/policy phrase not matching any corpus product
    generic_stops = {
        "health insurance", "new health", "my policy", "health policy", "group health",
        "individual health", "medical insurance", "indian", "irdai", "master circular",
        "room rent", "single private", "general ward", "pre existing", "day care",
    }
    for m_gen in re.finditer(
        r"\b([A-Z][A-Za-z0-9+]+(?:\s+[A-Z][A-Za-z0-9+]+){1,3})\s+(?:policy|plan|insurance)\b",
        question_text,
    ):
        cand_phrase = m_gen.group(1).strip()
        if cand_phrase.lower() not in generic_stops:
            reasons.append(f"Named product/plan '{cand_phrase}' does not match any corpus product.")
            uncertainties.append(f"'{cand_phrase}' is absent from the supplied corpus.")
            return "absent_from_corpus", [], [], reasons, uncertainties

    reasons.append("No specific insurance product or insurer identified in question.")
    return "unspecified", [], [], reasons, uncertainties


# ── 3. Edition resolution ───────────────────────────────────────────


def resolve_editions(
    product_docs: Sequence[DocumentMetadata],
    ctx: ExtractedContext,
    intents: Sequence[str],
    reference_date: date = REFERENCE_DATE,
) -> tuple[str, list[DocumentMetadata], list[str], list[str], list[str]]:
    """
    Resolve applicable policy edition(s) for a single product's documents.

    Returns:
        ``(edition_status, selected_docs, reasons, assumptions, uncertainties)``
    """
    docs = sorted(
        product_docs,
        key=lambda d: (d.uin_version or 0, d.filing_fy or "", d.pdf_filename),
    )
    reasons: list[str] = []
    assumptions: list[str] = []
    uncertainties: list[str] = []

    if not docs:
        return "not_applicable", [], reasons, assumptions, uncertainties

    # Single-edition product
    if len(docs) == 1:
        doc = docs[0]
        if ctx.explicit_edition and doc.edition and ctx.explicit_edition != doc.edition.lower():
            uncertainties.append(
                f"Requested edition {ctx.explicit_edition}, but only {doc.edition} ({doc.pdf_filename}) exists in corpus."
            )
            return "uncertain", docs, reasons, assumptions, uncertainties
        if ctx.explicit_uin or ctx.explicit_edition:
            reasons.append(f"Confirmed single corpus edition via explicit identifier: {doc.pdf_filename} (FY {doc.filing_fy}).")
            return "confirmed", docs, reasons, assumptions, uncertainties
        reasons.append(
            f"Only edition in supplied corpus: {doc.pdf_filename} (FY {doc.filing_fy}); customer UIN/edition not explicitly specified."
        )
        return "corpus_only", docs, reasons, assumptions, uncertainties

    # Multi-edition product
    if "edition_comparison" in intents:
        reasons.append("Edition comparison intent detected; retaining all editions.")
        return "uncertain", docs, reasons, assumptions, uncertainties

    # 1. Explicit UIN
    if ctx.explicit_uin:
        uin_hits = [d for d in docs if (d.uin or "").upper() == ctx.explicit_uin]
        if uin_hits:
            reasons.append(f"Confirmed edition via explicit UIN {ctx.explicit_uin}.")
            return "confirmed", uin_hits, reasons, assumptions, uncertainties

    # 2. Explicit edition identifier (v1 / v2)
    if ctx.explicit_edition:
        ed_hits = [
            d for d in docs
            if (d.edition or "").lower() == ctx.explicit_edition.lower()
            or (d.uin_version is not None and f"v{d.uin_version}" == ctx.explicit_edition.lower())
        ]
        if ed_hits:
            reasons.append(f"Confirmed edition via explicit edition label '{ctx.explicit_edition}'.")
            return "confirmed", ed_hits, reasons, assumptions, uncertainties

    # 3. Temporal reasoning from last_renewal_date or purchase_date
    relevant_dt: date | None = parse_date_string(ctx.last_renewal_date)
    date_source = "last_renewal_date"

    if relevant_dt is None:
        purchase_dt = parse_date_string(ctx.purchase_date)
        if purchase_dt is not None:
            # Only infer later renewals if annual renewal frequency is explicitly stated
            if ctx.renewal_frequency == "annual":
                # Compute latest annual anniversary on or before reference_date
                yr = reference_date.year
                try:
                    cand_anniv = date(yr, purchase_dt.month, purchase_dt.day)
                except ValueError:
                    cand_anniv = date(yr, purchase_dt.month, 28)
                if cand_anniv > reference_date:
                    try:
                        cand_anniv = date(yr - 1, purchase_dt.month, purchase_dt.day)
                    except ValueError:
                        cand_anniv = date(yr - 1, purchase_dt.month, 28)
                relevant_dt = max(purchase_dt, cand_anniv)
                date_source = "inferred_annual_renewal"
                assumptions.append(
                    f"Used latest annual renewal date {relevant_dt.isoformat()} from explicit annual renewal frequency and purchase date {purchase_dt.isoformat()}."
                )
            elif ctx.policy_tenure_years is not None and ctx.policy_tenure_years >= 2:
                # Multi-year tenure without intermediate renewal: policy still in initial term if before purchase + tenure
                try:
                    term_end = date(
                        purchase_dt.year + ctx.policy_tenure_years,
                        purchase_dt.month,
                        purchase_dt.day,
                    )
                except ValueError:
                    term_end = date(
                        purchase_dt.year + ctx.policy_tenure_years,
                        purchase_dt.month,
                        28,
                    )
                if reference_date < term_end:
                    relevant_dt = purchase_dt
                    date_source = "multi_year_initial_term"
                    assumptions.append(
                        f"Policy has {ctx.policy_tenure_years}-year tenure from {purchase_dt.isoformat()} (term ends {term_end.isoformat()}), so purchase date governs."
                    )
                else:
                    # Term ended before reference date, renewal date unknown
                    relevant_dt = None
                    uncertainties.append(
                        f"Multi-year term from {purchase_dt.isoformat()} ended on {term_end.isoformat()}, but subsequent renewal date is unknown."
                    )
            else:
                relevant_dt = purchase_dt
                date_source = "purchase_date"
                uncertainties.append(
                    "Purchase date provided without explicit last renewal date; annual renewals are not inferred."
                )

    if relevant_dt is None:
        reasons.append("No purchase/renewal date or explicit edition provided; retaining all editions.")
        uncertainties.append("Applicable policy edition is uncertain due to missing purchase/renewal date.")
        return "uncertain", docs, reasons, assumptions, uncertainties

    # Compare relevant_dt against newer edition's filing FY interval
    older_doc = docs[0]
    newer_doc = docs[-1]
    newer_interval = filing_fy_interval(newer_doc.filing_fy)

    if newer_interval is None:
        uncertainties.append("Newer edition lacks filing FY interval; retaining all editions.")
        return "uncertain", docs, reasons, assumptions, uncertainties

    fy_start, fy_end = newer_interval
    if relevant_dt < fy_start:
        reasons.append(
            f"{date_source} ({relevant_dt.isoformat()}) predates {newer_doc.edition or 'newer'} filing FY "
            f"{newer_doc.filing_fy} (starts {fy_start.isoformat()}); selecting {older_doc.pdf_filename}."
        )
        return "inferred", [older_doc], reasons, assumptions, uncertainties

    if fy_start <= relevant_dt <= fy_end:
        reasons.append(
            f"{date_source} ({relevant_dt.isoformat()}) falls inside {newer_doc.edition or 'newer'} filing FY "
            f"{newer_doc.filing_fy} ({fy_start.isoformat()} to {fy_end.isoformat()}); exact transition date unavailable."
        )
        uncertainties.append(
            f"Customer date {relevant_dt.isoformat()} falls within filing FY {newer_doc.filing_fy}; retrieving both editions."
        )
        return "uncertain", docs, reasons, assumptions, uncertainties

    # relevant_dt > fy_end
    reasons.append(
        f"{date_source} ({relevant_dt.isoformat()}) is after {newer_doc.edition or 'newer'} filing FY "
        f"{newer_doc.filing_fy} (ended {fy_end.isoformat()}); treating {newer_doc.pdf_filename} as likely edition."
    )
    assumptions.append(
        f"Heuristic: date {relevant_dt.isoformat()} follows filing FY {newer_doc.filing_fy}, though filing FY is not an exact effective date."
    )
    return "inferred", [newer_doc], reasons, assumptions, uncertainties


# ── 4. Regulatory applicability resolution ──────────────────────────


def _precision_end_date(start_dt: date, precision: str) -> date:
    """Return the inclusive end date for a 'month' or 'year' precision date."""
    if precision == "month":
        last_day = calendar.monthrange(start_dt.year, start_dt.month)[1]
        return date(start_dt.year, start_dt.month, last_day)
    if precision == "year":
        return date(start_dt.year, 12, 31)
    return start_dt


def resolve_regulatory_applicability(
    ctx: ExtractedContext,
    question_text: str,
    product_status: str,
    registry: Sequence[DocumentMetadata],
    reference_date: date = REFERENCE_DATE,
) -> tuple[str, list[DocumentMetadata], list[dict[str, Any]], list[str], list[str], list[str]]:
    """
    Determine regulatory applicability and precedence under Assessment Rule 2.

    Returns:
        ``(reg_status, reg_docs, reg_details, reasons, assumptions, uncertainties)``
    """
    reg_docs = [m for m in registry if m.doc_type == "regulation"]
    reasons: list[str] = []
    assumptions: list[str] = []
    uncertainties: list[str] = []

    has_explicit_reg = bool(_REGULATORY_EXPLICIT_RE.search(question_text))
    has_reg_topic = bool(_REGULATORY_TOPIC_RE.search(question_text))
    is_cashless_timeline = bool(_CASHLESS_TIMELINE_RE.search(question_text))

    # Case A: General regulatory question (no specific policy product targeted)
    if product_status == "unspecified" and (has_explicit_reg or has_reg_topic):
        reasons.append("General regulatory question with no customer policy specified; prioritizing IRDAI documents.")
        details = _build_reg_details(reg_docs, is_cashless_timeline)
        return "general_regulatory_question", reg_docs, details, reasons, assumptions, uncertainties

    # Pure product question with no regulatory topic/explicit mention
    if not has_explicit_reg and not has_reg_topic:
        return "not_relevant", [], [], reasons, assumptions, uncertainties

    # Policy + regulatory topic/explicit mention
    details = _build_reg_details(reg_docs, is_cashless_timeline)
    # Effective threshold date: 2024-07-31 for cashless 1h/discharge 3h procedures, else 2024-05-29 (Master Circular) / 2024-04-01 (Gazette)
    threshold_str = "2024-07-31" if is_cashless_timeline else "2024-05-29"
    threshold_dt = date.fromisoformat(threshold_str)

    renewal_dt = parse_date_string(ctx.last_renewal_date)
    purchase_dt = parse_date_string(ctx.purchase_date)

    # Check explicit annual renewal inference
    if renewal_dt is None and purchase_dt is not None and ctx.renewal_frequency == "annual":
        yr = reference_date.year
        try:
            cand = date(yr, purchase_dt.month, purchase_dt.day)
        except ValueError:
            cand = date(yr, purchase_dt.month, 28)
        if cand > reference_date:
            try:
                cand = date(yr - 1, purchase_dt.month, purchase_dt.day)
            except ValueError:
                cand = date(yr - 1, purchase_dt.month, 28)
        if cand > purchase_dt:
            renewal_dt = cand
            assumptions.append(
                f"Annual renewal frequency establishes renewal on {renewal_dt.isoformat()}."
            )

    if renewal_dt is not None:
        # Check imprecise month/year boundary overlap
        ren_prec = ctx.last_renewal_date_precision or "day"
        if ren_prec in ("month", "year"):
            ren_range = _precision_end_date(renewal_dt, ren_prec)
            if renewal_dt < threshold_dt <= ren_range:
                reasons.append(
                    f"Last renewal ({ctx.last_renewal_date}, {ren_prec} precision) spans regulatory effective threshold ({threshold_str}); applicability is uncertain."
                )
                uncertainties.append(
                    f"Renewal date has {ren_prec} precision and overlaps regulatory effective date {threshold_str}."
                )
                return "uncertain", reg_docs, details, reasons, assumptions, uncertainties
        if renewal_dt > threshold_dt:
            reasons.append(
                f"Last renewal ({renewal_dt.isoformat()}) is after regulatory effective threshold ({threshold_str}); regulation takes precedence on conflict."
            )
            return "applicable", reg_docs, details, reasons, assumptions, uncertainties
        if renewal_dt == threshold_dt:
            reasons.append(
                f"Last renewal ({renewal_dt.isoformat()}) is on the exact regulatory effective threshold ({threshold_str}); treated as qualifying renewal."
            )
            assumptions.append(
                f"Equal-date boundary ({threshold_str}): renewal on the effective date is treated as subject to the regulation."
            )
            return "applicable", reg_docs, details, reasons, assumptions, uncertainties
        reasons.append(
            f"Last renewal ({renewal_dt.isoformat()}) precedes regulatory effective threshold ({threshold_str}); policy wording governs unless a later renewal occurred."
        )
        return "not_applicable", reg_docs, details, reasons, assumptions, uncertainties

    if purchase_dt is not None:
        pur_prec = ctx.purchase_date_precision or "day"
        if pur_prec in ("month", "year"):
            pur_range = _precision_end_date(purchase_dt, pur_prec)
            if purchase_dt < threshold_dt <= pur_range:
                reasons.append(
                    f"Purchase date ({ctx.purchase_date}, {pur_prec} precision) spans regulatory effective threshold ({threshold_str}); applicability is uncertain."
                )
                uncertainties.append(
                    f"Purchase date has {pur_prec} precision and overlaps regulatory effective date {threshold_str}."
                )
                return "uncertain", reg_docs, details, reasons, assumptions, uncertainties
        if purchase_dt >= threshold_dt:
            reasons.append(
                f"Policy purchased ({purchase_dt.isoformat()}) on/after regulatory effective threshold ({threshold_str}); new-policy regulatory compliance applies."
            )
            assumptions.append(
                "New policy issued on/after regulatory effective date (distinct from the renewal-based conflict rule for pre-existing policies)."
            )
            return "applicable", reg_docs, details, reasons, assumptions, uncertainties
        else:
            reasons.append(
                f"Policy purchased ({purchase_dt.isoformat()}) before {threshold_str} and no renewal date provided; regulatory applicability is uncertain."
            )
            uncertainties.append(
                "Missing last renewal date: cannot confirm whether a renewal occurred after the regulation took effect."
            )
            return "uncertain", reg_docs, details, reasons, assumptions, uncertainties

    reasons.append("Regulatory-relevant policy question without purchase/renewal dates; applicability is uncertain.")
    uncertainties.append(
        "Missing purchase/renewal dates: regulatory precedence depends on first renewal after regulation effective date."
    )
    return "uncertain", reg_docs, details, reasons, assumptions, uncertainties


def _build_reg_details(
    reg_docs: Sequence[DocumentMetadata],
    is_cashless_timeline: bool,
) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for d in reg_docs:
        rule = REGULATORY_RULES.get(d.pdf_filename, {})
        entry: dict[str, Any] = {
            "pdf_filename": d.pdf_filename,
            "issue_date": d.regulatory_issue_date or rule.get("issue_date"),
            "effective_date": d.regulatory_effective_date or rule.get("effective_date"),
            "provenance": rule.get("provenance", "; ".join(d.provenance_notes)),
        }
        if is_cashless_timeline and "cashless_1h_discharge_3h" in rule.get("clause_deadlines", {}):
            entry["clause_specific_deadline"] = rule["clause_deadlines"]["cashless_1h_discharge_3h"]
        details.append(entry)
    return details


# ── 5. Intent classification ────────────────────────────────────────


def classify_intents(
    question_text: str,
    ctx: ExtractedContext,
    product_status: str,
    resolved_products: Sequence[str],
    reg_status: str,
) -> list[str]:
    """Deterministic multi-label question intent classification."""
    intents: list[str] = []

    if len(resolved_products) >= 2:
        intents.append("product_comparison")
    elif product_status in ("identified", "ambiguous"):
        intents.append("policy_specific")

    if _COMPARISON_RE.search(question_text):
        if ctx.explicit_edition or "edition" in question_text.lower() or "v1" in question_text.lower() or "v2" in question_text.lower():
            if "edition_comparison" not in intents:
                intents.append("edition_comparison")
        elif len(resolved_products) >= 2 and "product_comparison" not in intents:
            intents.append("product_comparison")

    if reg_status == "general_regulatory_question":
        intents.append("general_regulation")
    elif reg_status in ("applicable", "not_applicable", "uncertain") and product_status in ("identified", "ambiguous"):
        intents.append("policy_regulation_conflict")

    if ctx.addons:
        intents.append("addon_specific")

    if not intents:
        intents.append("general_or_unknown")

    return intents


# ── 6. RetrievalPlan builder ────────────────────────────────────────


def build_retrieval_plan(
    question: QuestionRecord,
    registry: Sequence[DocumentMetadata],
    config: AppConfig | None = None,
) -> RetrievalPlan:
    """
    Build a complete ``RetrievalPlan`` for a ``QuestionRecord``.
    Never accesses reference answers or citations.
    """
    cfg = config or AppConfig()
    ref_date = cfg.reference_date
    q_text = question.question.strip()

    ctx = extract_question_context(question)
    product_status, resolved_products, candidate_docs, prod_reasons, prod_uncert = (
        resolve_products(ctx, q_text, registry)
    )
    reg_status, reg_docs, reg_details, reg_reasons, reg_assump, reg_uncert = (
        resolve_regulatory_applicability(ctx, q_text, product_status, registry, ref_date)
    )
    intents = classify_intents(q_text, ctx, product_status, resolved_products, reg_status)

    all_reasons = list(prod_reasons)
    all_assumptions = list(reg_assump)
    all_uncertainties = list(ctx.contradictions) + list(prod_uncert) + list(reg_uncert)

    selected_editions: list[DocumentMetadata] = []
    edition_status = "not_applicable"

    # Resolve editions per product
    if product_status in ("identified", "ambiguous") and candidate_docs:
        by_prod: dict[str, list[DocumentMetadata]] = {}
        for d in candidate_docs:
            by_prod.setdefault(f"{d.insurer}|{d.product_name}", []).append(d)

        ed_statuses: list[str] = []
        for p_key, p_docs in by_prod.items():
            ed_st, ed_docs, ed_r, ed_a, ed_u = resolve_editions(
                p_docs, ctx, intents, ref_date
            )
            ed_statuses.append(ed_st)
            selected_editions.extend(ed_docs)
            all_reasons.extend(ed_r)
            all_assumptions.extend(ed_a)
            all_uncertainties.extend(ed_u)

        if all(s == "confirmed" for s in ed_statuses) and product_status == "identified":
            edition_status = "confirmed"
        elif all(s == "corpus_only" for s in ed_statuses) and product_status == "identified":
            edition_status = "corpus_only"
        elif any(s == "uncertain" for s in ed_statuses) or product_status == "ambiguous":
            edition_status = "uncertain"
        else:
            edition_status = "inferred"

    all_reasons.extend(reg_reasons)

    # Build RetrievalGroups with fair budget allocation
    groups: list[RetrievalGroup] = []
    total_budget = cfg.evidence_token_budget
    total_k = cfg.final_top_k

    # Case: Named product explicitly absent from corpus
    if product_status == "absent_from_corpus":
        # Do not substitute another product; optionally retrieve general regulation only if explicitly asked
        if reg_status in ("general_regulatory_question", "applicable", "uncertain"):
            groups.append(
                RetrievalGroup(
                    group_id="regulation",
                    purpose="Regulatory context (named policy absent from corpus)",
                    allowed_doc_ids=[d.doc_id for d in reg_docs],
                    query=q_text,
                    doc_type="regulation",
                    requested_count=min(4, total_k),
                    token_budget=total_budget // 2,
                    applicability_status=reg_status,
                )
            )

    # Case: General regulation question
    elif reg_status == "general_regulatory_question":
        groups.append(
            RetrievalGroup(
                group_id="regulation",
                purpose="General regulatory evidence",
                allowed_doc_ids=[d.doc_id for d in reg_docs],
                query=q_text,
                doc_type="regulation",
                requested_count=total_k,
                token_budget=total_budget,
                applicability_status=reg_status,
            )
        )

    # Case: Product identified or ambiguous
    elif selected_editions:
        # Check if multiple editions or multiple products need independent groups
        include_reg = reg_status in ("applicable", "not_applicable", "uncertain") and bool(reg_docs)
        reg_share = 1 if include_reg else 0
        total_slots = len(selected_editions) + reg_share
        per_group_budget = max(600, total_budget // max(1, total_slots))
        per_group_k = max(2, total_k // max(1, total_slots))

        # Enrich policy query with add-ons if available
        policy_query = q_text
        if ctx.addons:
            missing_addons = [a for a in ctx.addons if a.lower() not in q_text.lower()]
            if missing_addons:
                policy_query = f"{q_text} {' '.join(missing_addons)}"

        for idx, ed_doc in enumerate(selected_editions):
            ed_label = ed_doc.edition or f"v{ed_doc.uin_version or 1}"
            groups.append(
                RetrievalGroup(
                    group_id=f"policy_{idx}_{ed_label}",
                    purpose=f"Policy evidence: {ed_doc.product_name} ({ed_label}, FY {ed_doc.filing_fy})",
                    allowed_doc_ids=[ed_doc.doc_id],
                    query=policy_query,
                    doc_type="policy",
                    requested_count=per_group_k if len(selected_editions) > 1 or include_reg else total_k,
                    token_budget=per_group_budget if len(selected_editions) > 1 or include_reg else total_budget,
                )
            )

        if include_reg:
            groups.append(
                RetrievalGroup(
                    group_id="regulation",
                    purpose="Regulatory evidence for precedence/applicability check",
                    allowed_doc_ids=[d.doc_id for d in reg_docs],
                    query=q_text,
                    doc_type="regulation",
                    requested_count=max(2, per_group_k),
                    token_budget=per_group_budget,
                    applicability_status=reg_status,
                )
            )

    # Case: Unspecified product and not clearly regulatory -> broad fallback
    else:
        groups.append(
            RetrievalGroup(
                group_id="broad_fallback",
                purpose="Unrestricted broad retrieval (no product or regulation filter)",
                allowed_doc_ids=[d.doc_id for d in registry],
                query=q_text,
                doc_type="any",
                requested_count=total_k,
                token_budget=total_budget,
            )
        )

    ed_dicts = [
        {
            "doc_id": d.doc_id,
            "pdf_filename": d.pdf_filename,
            "product_name": d.product_name,
            "edition": d.edition,
            "uin": d.uin,
            "filing_fy": d.filing_fy,
        }
        for d in selected_editions
    ]

    return RetrievalPlan(
        original_question=q_text,
        extracted_context=ctx,
        intents=intents,
        product_status=product_status,
        resolved_products=resolved_products,
        edition_status=edition_status,
        resolved_editions=ed_dicts,
        regulatory_status=reg_status,
        regulatory_details=reg_details,
        retrieval_groups=groups,
        assumptions=all_assumptions,
        uncertainties=all_uncertainties,
        resolution_reasons=all_reasons,
    )


# ── 7. Multi-group retrieval orchestration ──────────────────────────


def retrieve_with_plan(
    question: QuestionRecord,
    retriever: HybridRetriever,
    config: AppConfig | None = None,
    expand_context: bool = False,
) -> tuple[list[RetrievedPassage], RetrievalPlan, TraceRecord]:
    """
    Execute multi-group retrieval according to ``build_retrieval_plan``
    and return ``(final_passages, plan, trace_record)``.
    """
    t0 = time.perf_counter()
    cfg = config or retriever.config
    plan = build_retrieval_plan(question, retriever.registry, cfg)

    if not plan.retrieval_groups:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace = _build_trace(question.id, [], plan, elapsed_ms)
        return [], plan, trace

    # Run each retrieval group independently
    group_results: list[list[RetrievedPassage]] = []
    for grp in plan.retrieval_groups:
        filt = RetrievalFilter(allowed_doc_ids=set(grp.allowed_doc_ids))
        hits = retriever.search(
            grp.query,
            filt=filt,
            top_k=grp.requested_count,
            expand_context=expand_context,
            evidence_token_budget=grp.token_budget,
        )
        for h in hits:
            h.retrieval_group = grp.group_id
        group_results.append(hits)

    # Interleave / merge groups fairly without comparing raw RRF scores across groups
    final_passages: list[RetrievedPassage] = []
    seen_win_ids: set[str] = set()
    used_tokens = 0
    total_budget = cfg.evidence_token_budget
    max_passages = cfg.final_top_k

    # Round-robin across groups so no required edition or regulation group is starved
    max_len = max((len(g) for g in group_results), default=0)
    for rank_i in range(max_len):
        for g_hits in group_results:
            if rank_i >= len(g_hits):
                continue
            p = g_hits[rank_i]
            if p.window_id and p.window_id in seen_win_ids:
                continue

            # Deduplicate near-identical passages on the same page
            is_dup = any(
                prev.doc == p.doc and prev.page == p.page and _token_jaccard(prev.text, p.text) > 0.70
                for prev in final_passages
            )
            if is_dup:
                continue

            p_toks = _estimate_tokens(p.text, retriever)
            if final_passages and used_tokens + p_toks > total_budget:
                continue

            final_passages.append(p)
            if p.window_id:
                seen_win_ids.add(p.window_id)
            used_tokens += p_toks

            if len(final_passages) >= max_passages:
                break
        if len(final_passages) >= max_passages:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    trace = _build_trace(question.id, final_passages, plan, elapsed_ms)
    return final_passages, plan, trace


def _estimate_tokens(text: str, retriever: HybridRetriever) -> int:
    tok = getattr(retriever.embedder, "tokenizer", None)
    if tok is not None and hasattr(tok, "encode"):
        try:
            return len(tok.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return len(text.split())


def _build_trace(
    qid: str,
    passages: list[RetrievedPassage],
    plan: RetrievalPlan,
    elapsed_ms: float,
) -> TraceRecord:
    return TraceRecord(
        id=qid,
        passages=passages,
        resolved_product=", ".join(plan.resolved_products) if plan.resolved_products else plan.product_status,
        selected_editions=[e["pdf_filename"] for e in plan.resolved_editions],
        regulatory_applicability=plan.regulatory_status,
        retrieval_groups=[g.to_dict() for g in plan.retrieval_groups],
        resolution_reasons=plan.resolution_reasons,
        assumptions=plan.assumptions,
        uncertainties=plan.uncertainties,
        timing_ms=round(elapsed_ms, 2),
    )


# ── Backward-compatible Phase 1/2 stub signature ───────────────────


def resolve_applicable_edition(
    product_editions: list[DocumentMetadata],
    reference_date_str: str = "2026-12-01",
) -> DocumentMetadata | None:
    """Determine which edition applies when a single unambiguous winner exists."""
    ref_dt = parse_date_string(reference_date_str) or REFERENCE_DATE
    _, selected, _, _, _ = resolve_editions(
        product_editions, ExtractedContext(), intents=[], reference_date=ref_dt
    )
    return selected[0] if len(selected) == 1 else None
