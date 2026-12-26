"""Removes personal details from text written by the public, and repairs its encoding."""

import re
from typing import Any

# Full VINs, and the partial ones NHTSA publishes (first 11 characters). VINs never
# use I, O or Q.
_VIN_RE = re.compile(r"(\bvin\b\W{0,5}(?:is\W+|no\W+|number\W+)?)?\b([A-HJ-NPR-Z0-9]{8,17})\b", re.I)
# How VINs of the covered brands start
_OUR_VIN_STARTS = ("5YJ", "7SA", "LRW", "XP7", "KM8", "KMH", "7YA", "1G1")
_VIN_WEIGHTS = (8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2)
_VIN_VALUES = dict(zip("ABCDEFGHJKLMNPRSTUVWXYZ", map(int, "12345678123457923456789")))
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I)
_PHONE_RE = re.compile(
    r"(?<![\w./-])(?:\+?1[\s.-]?)?(?:\([2-9]\d{2}\)\s?|[2-9]\d{2}[\s.-]?)[2-9]\d{2}[\s.-]?\d{4}(?![\w-])"
)


def _has_valid_check_digit(vin: str) -> bool:
    total = sum(w * (int(c) if c.isdigit() else _VIN_VALUES[c]) for c, w in zip(vin, _VIN_WEIGHTS))
    return vin[8] == "0123456789X"[total % 11]


def _hide_vin(match: re.Match[str]) -> str:
    """Hide only real VINs: software versions and part numbers look similar."""
    label, token = match.group(1) or "", match.group(2).upper()
    mixed = bool(re.search(r"\d", token) and re.search("[A-Z]", token))
    is_vin = mixed and (
        bool(label)
        or (len(token) >= 11 and token.startswith(_OUR_VIN_STARTS))
        or (len(token) == 17 and _has_valid_check_digit(token))
    )
    return f"{label}[VIN removed]" if is_vin else match.group()


def redact(text: str) -> str:
    text = _EMAIL_RE.sub("[email removed]", text)
    text = _VIN_RE.sub(_hide_vin, text)
    return _PHONE_RE.sub("[phone removed]", text)


def redact_all(value: Any) -> Any:
    """Apply `redact` to every string inside JSON-like data."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: redact_all(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_all(v) for v in value]
    return value


def _utf8(match: re.Match[str]) -> str:
    try:
        return match.group().encode("latin-1").decode("utf-8")
    except UnicodeDecodeError:
        return match.group()


def fix_encoding(text: str) -> str:
    """Repair characters that were saved with the wrong encoding, e.g. in bulletin files."""
    text = re.sub("[\u00c2-\u00f4][\u0080-\u00bf]+", _utf8, text)
    text = re.sub(
        "[\u0080-\u009f]", lambda m: m.group().encode("latin-1").decode("cp1252", "ignore"), text
    )
    return text.replace("\u00a0", " ")
