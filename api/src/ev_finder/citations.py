import re
from dataclasses import dataclass
from datetime import datetime

NO_EVIDENCE_MESSAGE = "No matching records found."
COUNTS_DISCLAIMER = (
    "Complaint counts reflect submitted owner reports, not failure rates."
)

# Matches [11572251], [24V868000], [ODI 11572251], [Recall 24V868000], or [11572251, 24V868000]
_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_RECORD_ID_RE = re.compile(r"\b(\d{7,9}|\d{2}[A-Z]\d{6})\b")

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "safety_verdict",
        re.compile(
            r"\b(?:this|the)\s+(?:\d{4}\s+)?(?:(?:hyundai|tesla|chevrolet|chevy)\s+)?"
            r"(?:car|vehicle|ev|ioniq\s*5(?:\s*n)?|model\s*3|bolt(?:\s*ev)?)\s+"
            r"(?:is|are)\s+(?:completely\s+|totally\s+|generally\s+|very\s+|not\s+)?(?:safe|unsafe)\b"
            r"|\bsafe\s+to\s+drive\b"
            r"|\bunsafe\s+to\s+drive\b",
            re.IGNORECASE,
        ),
    ),
    (
        "diy_high_voltage",
        re.compile(
            r"\b(?:disconnect|unplug|cut|open|remove|probe|test|bypass|service|replace)\b"
            r"[^.\n]{0,40}\b(?:high[\s-]?voltage|hv\s+battery|orange\s+cable|traction\s+battery|service\s+plug)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class CitationCheckResult:
    valid: bool
    cited_ids: list[str]
    invalid_ids: list[str]
    reason: str | None = None


def extract_cited_ids(text: str) -> list[str]:
    """Extract unique record IDs cited inside square brackets in order of appearance."""
    seen: set[str] = set()
    found: list[str] = []
    for bracket_body in _BRACKET_RE.findall(text):
        for match in _RECORD_ID_RE.findall(bracket_body.upper()):
            if match not in seen:
                seen.add(match)
                found.append(match)
    return found


def verify_citations(
    answer_text: str,
    *,
    retrieved_ids: set[str],
    require_citation: bool = True,
) -> CitationCheckResult:
    """Verify every cited record ID came from the retrieved set."""
    cleaned = answer_text.strip()
    upper_retrieved = {rid.strip().upper() for rid in retrieved_ids if rid.strip()}
    cited = extract_cited_ids(cleaned)
    invalid = [rid for rid in cited if rid not in upper_retrieved]

    if invalid:
        return CitationCheckResult(
            valid=False,
            cited_ids=cited,
            invalid_ids=invalid,
            reason=f"Answer cited unretrieved record ID(s): {', '.join(invalid)}",
        )

    is_no_evidence = cleaned.lower().startswith(NO_EVIDENCE_MESSAGE.lower().rstrip("."))
    if require_citation and not is_no_evidence and not cited:
        return CitationCheckResult(
            valid=False,
            cited_ids=[],
            invalid_ids=[],
            reason="Answer made claims without citing any retrieved record ID.",
        )

    return CitationCheckResult(valid=True, cited_ids=cited, invalid_ids=[])


def check_safety_language(answer_text: str) -> list[str]:
    """Return rule names violated by safety verdicts or DIY high-voltage advice."""
    violations: list[str] = []
    for rule_name, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(answer_text):
            violations.append(rule_name)
    return violations


def format_no_recall_note(last_synced_at: datetime | None) -> str:
    """Honest recall-absence message covering only loaded data + last sync date."""
    if last_synced_at is None:
        return (
            "No recall found in the loaded NHTSA data "
            "(last sync date unavailable — this vehicle has not been synced yet)."
        )
    date_str = last_synced_at.date().isoformat()
    return (
        f"No recall found in the loaded NHTSA data "
        f"(covers loaded US NHTSA data only; last synced {date_str})."
    )
