"""Keyword and regex classifier distinguishing Aadhaar vs PAN cards."""

from __future__ import annotations

import re
from typing import Sequence

from .schemas import DocType, OCRToken

_AADHAAR_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"\bunique\s+identification(?:\s+authority)?\b", re.I), 4.0, "uidai_phrase"),
    (re.compile(r"\buidai\b", re.I), 3.0, "uidai_acronym"),
    (re.compile(r"\baadha{1,2}r\b", re.I), 4.0, "aadhaar_word"),
    (re.compile(r"\bmera\s+aadha{1,2}r\b|\bmeri\s+pehchan\b", re.I), 3.0, "aadhaar_tagline"),
    (re.compile(r"\benroll?ment\s*(?:no|number)?\b", re.I), 2.0, "enrolment"),
    (re.compile(r"\bgovernment\s+of\s+india\b", re.I), 2.0, "govt_of_india"),
    (re.compile(r"\bvid\s*[:\-]?\s*\d{4}[\s\-]*\d{4}[\s\-]*\d{4}[\s\-]*\d{4}\b", re.I), 2.5, "vid"),
    (re.compile(r"(?<!\d)[2-9]\d{3}[\s\-]+\d{4}[\s\-]+\d{4}(?!\d)"), 3.0, "uid_pattern"),
    (re.compile(r"आधार"), 4.0, "hi_aadhaar"),
    (re.compile(r"विशिष्ट\s+पहचान"), 4.0, "hi_uidai"),
    (re.compile(r"भारत\s+सरकार"), 1.5, "hi_govt"),
    (re.compile(r"जन्म\s+तिथि"), 1.0, "hi_dob"),
]

_PAN_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"\bincome\s+tax\s+department\b", re.I), 5.0, "itd"),
    (re.compile(r"\bpermanent\s+account\s+number\b", re.I), 5.0, "pan_phrase"),
    (re.compile(r"\bgovt\.?\s+of\s+india\b", re.I), 1.5, "govt_abbrev"),
    (re.compile(r"\bfather'?s?\s+name\b", re.I), 2.0, "father_name"),
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"), 3.5, "pan_pattern"),
    (re.compile(r"आयकर\s+विभाग"), 5.0, "hi_itd"),
    (re.compile(r"स्थायी\s+लेखा\s+संख्या"), 5.0, "hi_pan"),
    (re.compile(r"पिता\s+का\s+नाम"), 2.0, "hi_father"),
]

_MIN_CONFIDENCE_SCORE = 2.0


def _score_patterns(
    text: str, patterns: list[tuple[re.Pattern[str], float, str]]
) -> float:
    """Sum weights for all distinct pattern matches present in text."""
    total = 0.0
    for pattern, weight, _label in patterns:
        if pattern.search(text):
            total += weight
    return total


def classify_document(tokens: Sequence[OCRToken]) -> tuple[DocType, float, list[str]]:
    """Classify OCR tokens as AADHAAR, PAN, or UNKNOWN.

    Returns (doc_type, score, warnings).
    """
    joined = "\n".join(tok.text for tok in tokens if tok.text)
    if not joined.strip():
        return DocType.UNKNOWN, 0.0, ["DOC_TYPE_UNKNOWN: no OCR text detected"]

    aadhaar_score = _score_patterns(joined, _AADHAAR_PATTERNS)
    pan_score = _score_patterns(joined, _PAN_PATTERNS)

    if aadhaar_score >= _MIN_CONFIDENCE_SCORE and aadhaar_score > pan_score:
        return DocType.AADHAAR, aadhaar_score, []
    if pan_score >= _MIN_CONFIDENCE_SCORE and pan_score > aadhaar_score:
        return DocType.PAN, pan_score, []

    return (
        DocType.UNKNOWN,
        max(aadhaar_score, pan_score),
        [
            f"DOC_TYPE_UNKNOWN: ambiguous or insufficient keywords "
            f"(aadhaar={aadhaar_score:.1f}, pan={pan_score:.1f})"
        ],
    )
