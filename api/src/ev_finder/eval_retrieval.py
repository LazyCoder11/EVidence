import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, field_validator

RELEASE_GATE_RECALL_AT_8 = 0.85
MIN_GOLDEN_QUESTIONS = 50


class GoldenItem(BaseModel):
    """Schema for one line in evals/golden.jsonl."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    model_year: int | None = None
    source_type: Literal["complaint", "recall"] | None = None
    component: str | None = None
    category: str = "general"
    expected_record_ids: list[str] = Field(min_length=1)
    labeled_by: str = Field(min_length=1)
    notes: str | None = None

    @field_validator("make", "model")
    @classmethod
    def _upper_strip(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("expected_record_ids")
    @classmethod
    def _dedupe_ids(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in value:
            cleaned = str(raw).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        if not out:
            raise ValueError("expected_record_ids must contain at least one non-empty ID")
        return out


@dataclass(frozen=True)
class ItemEvalResult:
    id: str
    category: str
    question: str
    expected_record_ids: list[str]
    retrieved_record_ids: list[str]
    matched_record_ids: list[str]
    missed_record_ids: list[str]
    recall_at_k: float
    reciprocal_rank: float
    first_hit_rank: int | None


@dataclass(frozen=True)
class EvalSummary:
    k: int
    total_questions: int
    human_labeled_count: int
    recall_at_k: float
    mrr: float
    hit_rate: float
    gate_threshold: float
    gate_passed: bool
    warnings: list[str]
    by_category: dict[str, dict[str, float | int]]
    items: list[ItemEvalResult]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_golden_jsonl(path: Path) -> list[GoldenItem]:
    if not path.exists():
        raise FileNotFoundError(f"Golden set file not found: {path}")
    items: list[GoldenItem] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
            item = GoldenItem.model_validate(payload)
        except Exception as exc:
            raise ValueError(f"Invalid golden item at {path}:{line_no}: {exc}") from exc
        if item.id in seen_ids:
            raise ValueError(f"Duplicate golden item id {item.id!r} at {path}:{line_no}")
        seen_ids.add(item.id)
        items.append(item)
    return items


def dedupe_record_ids(docs: list[tuple[Document, float]]) -> list[str]:
    """Preserve rank order while deduplicating record_id across multiple chunks."""
    seen: set[str] = set()
    ordered: list[str] = []
    for doc, _ in docs:
        rid = str(doc.metadata.get("record_id", "")).strip()
        if rid and rid not in seen:
            seen.add(rid)
            ordered.append(rid)
    return ordered


def score_item(
    item: GoldenItem,
    retrieved_record_ids: list[str],
    *,
    k: int = 8,
) -> ItemEvalResult:
    top_k = retrieved_record_ids[:k]
    expected_set = set(item.expected_record_ids)
    matched = [rid for rid in top_k if rid in expected_set]
    missed = [rid for rid in item.expected_record_ids if rid not in set(top_k)]

    first_hit_rank: int | None = None
    for idx, rid in enumerate(top_k, start=1):
        if rid in expected_set:
            first_hit_rank = idx
            break

    recall_val = len(matched) / len(expected_set)
    rr_val = (1.0 / first_hit_rank) if first_hit_rank is not None else 0.0

    return ItemEvalResult(
        id=item.id,
        category=item.category,
        question=item.question,
        expected_record_ids=list(item.expected_record_ids),
        retrieved_record_ids=top_k,
        matched_record_ids=matched,
        missed_record_ids=missed,
        recall_at_k=recall_val,
        reciprocal_rank=rr_val,
        first_hit_rank=first_hit_rank,
    )


RetrieverFn = Callable[[GoldenItem, int], list[tuple[Document, float]]]


def evaluate_retrieval(
    items: list[GoldenItem],
    retriever_fn: RetrieverFn,
    *,
    k: int = 8,
    gate_threshold: float = RELEASE_GATE_RECALL_AT_8,
    require_min_questions: int = MIN_GOLDEN_QUESTIONS,
) -> EvalSummary:
    if not items:
        raise ValueError("Cannot evaluate an empty golden set.")

    results: list[ItemEvalResult] = []
    by_cat_buckets: dict[str, list[ItemEvalResult]] = defaultdict(list)

    for item in items:
        # Over-fetch slightly so multi-chunk docs don't squeeze out unique record IDs
        docs = retriever_fn(item, max(k * 2, k))
        retrieved_ids = dedupe_record_ids(docs)
        res = score_item(item, retrieved_ids, k=k)
        results.append(res)
        by_cat_buckets[item.category].append(res)

    n = len(results)
    mean_recall = sum(r.recall_at_k for r in results) / n
    mean_mrr = sum(r.reciprocal_rank for r in results) / n
    hit_rate = sum(1 for r in results if r.first_hit_rank is not None) / n

    human_labeled = sum(
        1 for it in items if it.labeled_by.strip().lower() not in ("", "draft", "unreviewed", "model")
    )
    warnings: list[str] = []
    if n < require_min_questions:
        warnings.append(
            f"Only {n} questions evaluated (AGENTS.md requires {require_min_questions}+)."
        )
    if human_labeled < n:
        warnings.append(
            f"{n - human_labeled}/{n} items are not marked as human-labeled."
        )

    by_category: dict[str, dict[str, float | int]] = {}
    for cat in sorted(by_cat_buckets):
        rows = by_cat_buckets[cat]
        cn = len(rows)
        by_category[cat] = {
            "count": cn,
            f"recall@{k}": round(sum(r.recall_at_k for r in rows) / cn, 4),
            "mrr": round(sum(r.reciprocal_rank for r in rows) / cn, 4),
            "hit_rate": round(sum(1 for r in rows if r.first_hit_rank is not None) / cn, 4),
        }

    gate_passed = (
        mean_recall >= gate_threshold
        and n >= require_min_questions
        and human_labeled == n
    )

    return EvalSummary(
        k=k,
        total_questions=n,
        human_labeled_count=human_labeled,
        recall_at_k=mean_recall,
        mrr=mean_mrr,
        hit_rate=hit_rate,
        gate_threshold=gate_threshold,
        gate_passed=gate_passed,
        warnings=warnings,
        by_category=by_category,
        items=results,
    )


def format_eval_report(summary: EvalSummary) -> str:
    k = summary.k
    lines = [
        f"Retrieval Evaluation (k={k})",
        f"  Questions:    {summary.total_questions} (human-labeled: {summary.human_labeled_count})",
        f"  recall@{k}:     {summary.recall_at_k:.4f} (gate >= {summary.gate_threshold:.2f})",
        f"  MRR:          {summary.mrr:.4f}",
        f"  hit@{k}:        {summary.hit_rate:.4f}",
        f"  Release gate: {'PASS' if summary.gate_passed else 'FAIL'}",
    ]
    for warn in summary.warnings:
        lines.append(f"  WARNING: {warn}")

    lines.append("\nBy category:")
    for cat, stats in summary.by_category.items():
        lines.append(
            f"  {cat:20s} n={stats['count']:2d}  recall@{k}={stats[f'recall@{k}']:.4f}  "
            f"MRR={stats['mrr']:.4f}  hit@{k}={stats['hit_rate']:.4f}"
        )

    misses = [r for r in summary.items if r.missed_record_ids]
    lines.append(f"\nItems with missed expected IDs: {len(misses)} / {summary.total_questions}")
    for m in misses[:15]:
        lines.append(
            f"  [{m.id}] r@{k}={m.recall_at_k:.2f} rr={m.reciprocal_rank:.2f} "
            f"missed={m.missed_record_ids} got={m.retrieved_record_ids}"
        )
    if len(misses) > 15:
        lines.append(f"  ... ({len(misses) - 15} more; pass --output to inspect all)")
    return "\n".join(lines)
