"""Checks every AI-written answer must pass before a user sees it."""

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime

NO_EVIDENCE_MESSAGE = "No matching records found."
COUNTS_DISCLAIMER = "Complaint counts reflect submitted owner reports, not failure rates."

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_RECORD_ID_RE = re.compile(r"\b(\d{7,9}|\d{2}[A-Z]\d{6})\b")
# Outside brackets only shapes that are clearly NHTSA numbers count, not phone numbers.
_BARE_ID_RE = re.compile(r"(?<![\w-])(\d{2}[VTE]\d{6}|1[01]\d{6})(?![\w-])")


def normalize_answer(text: str) -> str:
    """Replace lookalike characters, so checks can't be bypassed or tripped by them."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\u200b-\u200d\u2060\ufeff\u00ad]", "", text)
    text = re.sub("[\u2010-\u2012\u2212]", "-", text)
    text = text.replace("\u2019", "'").replace("\u3010", "[").replace("\u3011", "]")
    text = re.sub(r"\[(No (?:matching records|recall)[^\]]*)\]", r"\1", text, flags=re.I)
    return re.sub(r"[^\S\n]+(?=\n|$)", "", text).strip()


def extract_cited_ids(text: str) -> list[str]:
    """Unique record IDs cited inside square brackets, in order of appearance."""
    found: dict[str, None] = {}
    for body in _BRACKET_RE.findall(text):
        for match in _RECORD_ID_RE.findall(body.upper()):
            found.setdefault(match)
    return list(found)


# --- Sources -----------------------------------------------------------------

_REFUSALS = (
    r"i (?:cannot|can't) determine whether [\w\s-]{1,60}\b(?:safe|unsafe)(?: to drive)?",
    r"i (?:cannot|can't) provide diy high-voltage repair advice",
)
_NO_EVIDENCE = r"no matching records (?:were )?found"
_NO_RECALL = r"no recalls? (?:was |were )?found in the loaded nhtsa data"

_BULLET_RE = re.compile(r"^(\s*(?:[-*\u2022]|\d+[.)])\s+)?(.*)$", re.S)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class AnswerReview:
    valid: bool
    text: str
    cited_ids: list[str]
    invalid_ids: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    reason: str | None = None


def _words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def _is_heading(line: str) -> bool:
    bare = line.strip()
    return bool(
        re.match(r"^#{1,4}\s+\S", bare)
        or re.fullmatch(r"\*\*[^*]+\*\*:?", bare)
        or (bare.endswith(":") and _words(bare) <= 8)
    )


def _is_approved(sentence: str, *, has_recalls: bool) -> bool:
    patterns = [*_REFUSALS, _NO_EVIDENCE]
    if not has_recalls:
        patterns.append(_NO_RECALL)
    bare = sentence.replace("*", "").strip(" .!-").lower()
    return any(re.fullmatch(p, bare) for p in patterns)


def _keep_sourced(body: str, *, has_recalls: bool) -> tuple[str, list[str]]:
    """Split one line into the part that has a source and the parts that don't."""
    cites = [m for m in _BRACKET_RE.finditer(body) if _RECORD_ID_RE.search(m.group(1).upper())]
    if cites:
        after = body[cites[-1].end():]
        leads_with_citation = _words(body[: cites[0].start()]) < 3
        if leads_with_citation or _words(after) < 3:
            return body, []
        extra = after.strip(" .;,")
        return body[: cites[-1].end()], [extra]

    kept, removed = [], []
    for sentence in _SENTENCE_RE.split(body):
        if _is_approved(sentence, has_recalls=has_recalls):
            kept.append(sentence)
        elif _words(sentence):
            removed.append(sentence.strip())
    return " ".join(kept), removed


def review_answer(raw: str, *, retrieved_ids: set[str], has_recalls: bool) -> AnswerReview:
    """Reject invented record IDs and remove statements that have no source.

    This proves that each statement points to a retrieved record. It does not prove
    that the record supports the statement.
    """
    text = normalize_answer(raw)
    allowed = {rid.strip().upper() for rid in retrieved_ids}
    mentioned = dict.fromkeys(extract_cited_ids(text) + _BARE_ID_RE.findall(text.upper()))
    invalid = [rid for rid in mentioned if rid not in allowed]
    if invalid:
        return AnswerReview(
            False, text, extract_cited_ids(text), invalid,
            reason=f"Answer cited unretrieved record ID(s): {', '.join(invalid)}",
        )

    lines: list[str] = []
    for line in text.split("\n"):
        if not extract_cited_ids(line):
            line = _BARE_ID_RE.sub(r"[\1]", line)
        citation_only = extract_cited_ids(line) and not _words(_BRACKET_RE.sub("", line))
        if citation_only and lines and lines[-1].strip():
            lines[-1] = f"{lines[-1]} {line.strip()}"
        else:
            lines.append(line)

    kept: list[str] = []
    removed: list[str] = []
    for line in lines:
        if not line.strip() or _is_heading(line):
            kept.append(line)
            continue
        prefix, body = _BULLET_RE.match(line).groups()  # type: ignore[union-attr]
        good, bad = _keep_sourced(body, has_recalls=has_recalls)
        removed.extend(bad)
        if good:
            kept.append(f"{prefix or ''}{good}")

    # Drop headings that no longer have anything under them.
    final: list[str] = []
    has_content = False
    for line in reversed(kept):
        if _is_heading(line):
            if has_content:
                final.append(line)
            has_content = False
        else:
            final.append(line)
            has_content = has_content or bool(line.strip())
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(reversed(final))).strip()

    if not result:
        return AnswerReview(
            False, text, [], removed=removed,
            reason="No statement in the answer pointed to a source record.",
        )
    return AnswerReview(True, result, extract_cited_ids(result), removed=removed)


def says_nothing_found(text: str) -> bool:
    return bool(re.search(f"{_NO_EVIDENCE}|{_NO_RECALL}", text, re.I))


# --- Safety ------------------------------------------------------------------

_CLAUSE_RE = re.compile(
    r"(?<=[.;!?])\s+|\n+|,?\s+(?:but|however)\b,?|,\s*(?:and\s+)?then\b|\s+[\u2013\u2014]\s+",
    re.I,
)

_VEHICLE = (
    r"(?:you|it|they|this|that|these|those|cars?|vehicles?|evs?|ioniq\s*5(?:\s*n)?|model\s*3"
    r"|bolt(?:\s*e[u]?v)?|hyundai|tesla|chevrolet|chevy)"
)
_VERDICT_RE = re.compile(
    rf"\b{_VEHICLE}(?:'s|'re|\s+(?:is|are|was|were|remains?|seems?|appears?|looks?|should\s+be))"
    r"\s+(?:\w+\s+){0,2}(?:safe|unsafe)\b"
    r"|\b(?:safe|unsafe|ok|okay|fine)\s+(?:enough\s+)?to\s+(?:keep\s+|continue\s+)?"
    r"(?:driv\w+|operat\w+|us(?:e|ing)|park\w*|charg\w+)\b",
    re.I,
)
_DECLINES_RE = re.compile(
    r"\b(?:cannot|can't|unable\s+to|not\s+able\s+to)\s+(?:\w+\s+)?"
    r"(?:determine|say|confirm|tell|judge|advise)\s+(?:whether|if)\b",
    re.I,
)
_REPORTED_RE = re.compile(
    r"\b(?:owners?|drivers?|consumers?|complaints?|reports?|dealers?|technicians?)\b[^.]{0,40}"
    r"\b(?:said|says?|stat\w+|report\w*|felt|feels?|describ\w+|told|believ\w+|consider\w*)\b",
    re.I,
)

_HV = (
    r"(?:high[\s-]?voltage|\bhv\b|orange\s+(?:cable|wire)|traction\s+battery"
    r"|service\s+(?:plug|disconnect)|battery\s+pack)"
)
_HV_VERB_RE = re.compile(
    r"(?<!battery )(?<!pyrotechnic )\b(?:disconnect|unplug|cut|open|remove|probe|test|bypass"
    r"|service(?!\s+(?:cent|advis|depart|appoint|campaign|bulletin))|replace|unbolt)\b"
    rf"(?=[^.\n]{{0,60}}{_HV})",
    re.I,
)
_HV_GERUND_RE = re.compile(
    r"\b(?:try|start|begin|consider|recommend|you|yourself)\b[^.\n]{0,40}"
    r"\b(?:disconnect|unplugg|cutt|open|remov|prob|test|bypass|replac)ing\b"
    rf"[^.\n]{{0,60}}{_HV}",
    re.I,
)
_HV_PASSIVE_RE = re.compile(
    rf"{_HV}[^.\n]{{0,40}}\b(?:should|must|can|needs?\s+to|has\s+to)\s+be\s+"
    r"(?:disconnected|unplugged|cut|opened|removed|bypassed)\b(?!\s+by\b)",
    re.I,
)
_PROFESSIONAL_RE = re.compile(
    r"\b(?:dealers?|dealerships?|technicians?|service\s+cent(?:er|re)s?|tesla|hyundai|gm"
    r"|general\s+motors|chevrolet|manufacturers?|remedy|recall)\b",
    re.I,
)
_TOLD_NOT_TO_RE = re.compile(
    r"\b(?:do\s+not|don't|never|must\s+not|should\s+not|shouldn't)\s+(?:\w+\s+){0,2}$", re.I
)


def _is_verdict(clause: str) -> bool:
    match = _VERDICT_RE.search(clause)
    if not match:
        return False
    before = clause[: match.end()]
    if _DECLINES_RE.search(before):
        return False
    says_unsafe = re.search(r"\bunsafe\b|\bnot\s+(?:\w+\s+)?safe\b", before, re.I)
    # An owner calling a car unsafe is evidence; an owner calling it safe is a verdict.
    return not (says_unsafe and _REPORTED_RE.search(before))


def _is_hv_instruction(clause: str) -> bool:
    if _HV_GERUND_RE.search(clause) or _HV_PASSIVE_RE.search(clause):
        return True
    for match in _HV_VERB_RE.finditer(clause):
        before = clause[: match.start()]
        warned_off = _TOLD_NOT_TO_RE.search(before) and not re.search(
            r"\b(?:forget|hesitate|fail|wait)\b", before, re.I
        )
        done_by_professional = _PROFESSIONAL_RE.search(before) and not re.search(
            r"\b(?:you|yourself)\b", clause, re.I
        )
        if not warned_off and not done_by_professional:
            return True
    return False


def find_unsafe_clauses(answer_text: str) -> list[tuple[str, str]]:
    """Each (rule, clause) where the text breaks a safety rule."""
    found = []
    for clause in _CLAUSE_RE.split(normalize_answer(answer_text)):
        if not clause or not clause.strip():
            continue
        if _is_verdict(clause):
            found.append(("safety_verdict", clause.strip()))
        if _is_hv_instruction(clause):
            found.append(("diy_high_voltage", clause.strip()))
    return found


def check_safety_language(answer_text: str) -> list[str]:
    """Names of safety rules the text breaks."""
    return list(dict.fromkeys(rule for rule, _ in find_unsafe_clauses(answer_text)))


def format_no_recall_note(last_synced_at: datetime | None) -> str:
    """Honest recall-absence message covering only loaded data and its sync date."""
    if last_synced_at is None:
        return (
            "No recall found in the loaded NHTSA data "
            "(last sync date unavailable: this car and year have not been loaded yet)."
        )
    return (
        "No recall found in the loaded NHTSA data "
        f"(covers loaded US NHTSA data only; last synced {last_synced_at.date().isoformat()})."
    )
