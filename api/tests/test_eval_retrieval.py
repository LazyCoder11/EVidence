import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from ev_finder.eval_retrieval import (
    GoldenItem,
    dedupe_record_ids,
    evaluate_retrieval,
    format_eval_report,
    load_golden_jsonl,
    score_item,
)


def _doc(record_id: str) -> tuple[Document, float]:
    return (Document(page_content=f"text {record_id}", metadata={"record_id": record_id}), 0.5)


def test_load_golden_jsonl_validates_and_skips_comments(tmp_path: Path) -> None:
    p = tmp_path / "golden.jsonl"
    p.write_text(
        "\n".join(
            [
                "# Human-labeled header comment",
                "",
                json.dumps(
                    {
                        "id": "q1",
                        "question": "ICCU failure?",
                        "make": "hyundai",
                        "model": "ioniq 5",
                        "model_year": 2022,
                        "expected_record_ids": ["111", "111", "222"],
                        "labeled_by": "human",
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    items = load_golden_jsonl(p)
    assert len(items) == 1
    assert items[0].make == "HYUNDAI"
    assert items[0].model == "IONIQ 5"
    assert items[0].expected_record_ids == ["111", "222"]


def test_load_golden_jsonl_rejects_duplicate_ids_and_empty_expected(tmp_path: Path) -> None:
    dup = tmp_path / "dup.jsonl"
    row = {
        "id": "q1",
        "question": "Test?",
        "make": "HYUNDAI",
        "model": "IONIQ 5",
        "expected_record_ids": ["1"],
        "labeled_by": "human",
    }
    dup.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate golden item id"):
        load_golden_jsonl(dup)

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**row, "expected_record_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid golden item"):
        load_golden_jsonl(bad)


def test_dedupe_record_ids_preserves_rank_order() -> None:
    docs = [_doc("A"), _doc("A"), _doc("B"), _doc("A"), _doc("C")]
    assert dedupe_record_ids(docs) == ["A", "B", "C"]


def test_score_item_recall_and_mrr() -> None:
    item = GoldenItem(
        id="q1",
        question="test",
        make="HYUNDAI",
        model="IONIQ 5",
        expected_record_ids=["20", "40"],
        labeled_by="human",
    )
    res = score_item(item, ["10", "20", "30", "40", "50"], k=3)
    assert res.matched_record_ids == ["20"]
    assert res.missed_record_ids == ["40"]
    assert res.recall_at_k == pytest.approx(0.5)
    assert res.first_hit_rank == 2
    assert res.reciprocal_rank == pytest.approx(0.5)

    miss = score_item(item, ["10", "11", "12"], k=3)
    assert miss.recall_at_k == 0.0
    assert miss.reciprocal_rank == 0.0
    assert miss.first_hit_rank is None


def test_evaluate_retrieval_gate_checks() -> None:
    items = [
        GoldenItem(
            id=f"q{i}",
            question=f"q{i}",
            make="HYUNDAI",
            model="IONIQ 5",
            expected_record_ids=[str(i)],
            labeled_by="human",
        )
        for i in range(50)
    ]

    # All hits at rank 1 -> PASS
    ok_summary = evaluate_retrieval(items, lambda it, k: [_doc(it.expected_record_ids[0])], k=8)
    assert ok_summary.recall_at_k == 1.0
    assert ok_summary.mrr == 1.0
    assert ok_summary.gate_passed is True
    assert "PASS" in format_eval_report(ok_summary)

    # Below 0.85 recall -> FAIL
    def partial_retriever(it: GoldenItem, k: int) -> list[tuple[Document, float]]:
        idx = int(it.id[1:])
        return [_doc(it.expected_record_ids[0])] if idx < 40 else [_doc("MISS")]

    low_summary = evaluate_retrieval(items, partial_retriever, k=8)
    assert low_summary.recall_at_k == pytest.approx(0.8)
    assert low_summary.gate_passed is False

    # Draft / unreviewed label -> FAIL even with recall 1.0
    draft_items = [
        items[0].model_copy(update={"labeled_by": "draft"})
    ] + items[1:]
    draft_summary = evaluate_retrieval(
        draft_items, lambda it, k: [_doc(it.expected_record_ids[0])], k=8
    )
    assert draft_summary.recall_at_k == 1.0
    assert draft_summary.gate_passed is False
    assert any("not marked as human-labeled" in w for w in draft_summary.warnings)

    # Fewer than 50 questions -> FAIL even with recall 1.0
    small_summary = evaluate_retrieval(
        items[:10], lambda it, k: [_doc(it.expected_record_ids[0])], k=8
    )
    assert small_summary.recall_at_k == 1.0
    assert small_summary.gate_passed is False
    assert any("Only 10 questions" in w for w in small_summary.warnings)
