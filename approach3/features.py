"""
Feature extraction for XGBoost: span-level (parallel + keep/drop) and document-level (gate).
All features are numeric or categorical so XGBoost can use them.
"""

import re
from typing import Any, Dict, List


# ---- Regex patterns (used as binary or count features) ----
RE_EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
RE_PHONE = re.compile(r"\+?[\d\s\-()]{10,20}")
RE_CARD = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")
RE_CVV = re.compile(r"\b\d{3,4}\b")
RE_AADHAAR = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
RE_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
RE_IFSC = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
RE_UPI = re.compile(r"[\w.-]+@[\w.-]+")
RE_IP = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
RE_URL = re.compile(r"https?://\S+")
RE_SECRET_KEY = re.compile(r"(api[_-]?key|secret|password|token)\s*[:=]\s*\S+", re.I)
RE_DIGITS = re.compile(r"\d+")
RE_ONLY_DIGITS = re.compile(r"^\d[\d\s\-]*$")


def span_features(span_text: str, category: str = "", hydra_score: float = 0.0) -> Dict[str, Any]:
    """
    Extract features for one span (for parallel classifier or keep/drop).
    span_text: the substring; category: head id (pii/pci/...); hydra_score: from Hydra if available.
    """
    s = (span_text or "").strip()
    length = len(s)
    word_count = len(s.split()) if s else 0

    return {
        "len": length,
        "word_count": word_count,
        "has_digits": 1 if RE_DIGITS.search(s) else 0,
        "only_digits": 1 if RE_ONLY_DIGITS.match(s) else 0,
        "regex_email": 1 if RE_EMAIL.search(s) else 0,
        "regex_phone": 1 if RE_PHONE.search(s) else 0,
        "regex_card": 1 if RE_CARD.search(s) else 0,
        "regex_cvv": 1 if RE_CVV.search(s) else 0,
        "regex_aadhaar": 1 if RE_AADHAAR.search(s) else 0,
        "regex_pan": 1 if RE_PAN.search(s) else 0,
        "regex_ifsc": 1 if RE_IFSC.search(s) else 0,
        "regex_upi": 1 if RE_UPI.search(s) else 0,
        "regex_ip": 1 if RE_IP.search(s) else 0,
        "regex_url": 1 if RE_URL.search(s) else 0,
        "regex_secret": 1 if RE_SECRET_KEY.search(s) else 0,
        "hydra_score": hydra_score,
        "category_pii": 1 if category == "pii" else 0,
        "category_pci": 1 if category == "pci" else 0,
        "category_phi": 1 if category == "phi" else 0,
        "category_finance": 1 if category == "finance" else 0,
        "category_secrets": 1 if category == "secrets" else 0,
    }


def doc_features(text: str) -> Dict[str, Any]:
    """Extract document-level features for the gate (sensitive or not)."""
    t = (text or "").strip()
    length = len(t)
    word_count = len(t.split()) if t else 0
    return {
        "doc_len": length,
        "doc_word_count": word_count,
        "has_email": 1 if RE_EMAIL.search(t) else 0,
        "has_phone": 1 if RE_PHONE.search(t) else 0,
        "has_card": 1 if RE_CARD.search(t) else 0,
        "has_aadhaar": 1 if RE_AADHAAR.search(t) else 0,
        "has_pan": 1 if RE_PAN.search(t) else 0,
        "has_secret": 1 if RE_SECRET_KEY.search(t) else 0,
        "digit_count": len(RE_DIGITS.findall(t)),
    }


def span_feature_columns() -> List[str]:
    """Column order for span features (same as in span_features dict, excluding span_text/label)."""
    return [
        "len", "word_count", "has_digits", "only_digits",
        "regex_email", "regex_phone", "regex_card", "regex_cvv",
        "regex_aadhaar", "regex_pan", "regex_ifsc", "regex_upi",
        "regex_ip", "regex_url", "regex_secret",
        "hydra_score",
        "category_pii", "category_pci", "category_phi", "category_finance", "category_secrets",
    ]


def doc_feature_columns() -> List[str]:
    """Column order for document features (gate)."""
    return [
        "doc_len", "doc_word_count",
        "has_email", "has_phone", "has_card", "has_aadhaar", "has_pan", "has_secret",
        "digit_count",
    ]
