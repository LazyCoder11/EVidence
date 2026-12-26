from datetime import datetime, timezone

from ev_finder.citations import COUNTS_DISCLAIMER, NO_EVIDENCE_MESSAGE
from ev_finder.eval_answers import (
    AnswerEvalCase,
    ClaimVerdict,
    FaithfulnessJudgment,
    evaluate_answer_case,
    format_answer_eval_report,
    summarize_answer_eval,
)
from ev_finder.qa_schemas import AskResponse, CountResponse, ExtractedQuery, SourceRecord


def _src(source_type: str, rid: str) -> SourceRecord:
    return SourceRecord(
        source_type=source_type,
        record_id=rid,
        make="HYUNDAI",
        model="IONIQ 5",
        model_year=2022,
        component="ELECTRICAL SYSTEM",
        excerpt="ICCU failure causing loss of drive power.",
    )


def test_evaluate_search_case_faithfulness_and_invalid_citation() -> None:
    case = AnswerEvalCase(
        id="t1",
        case_type="search_recall",
        question="Power loss?",
        expected_recall_ids=["24V868000"],
    )
    resp = AskResponse(
        status="answered",
        intent="search",
        answer="Recall exists [24V868000]. Owners reported power loss [11572251].",
        extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5", intent="search"),
        recalls=[_src("recall", "24V868000")],
        complaints=[_src("complaint", "11572251")],
        cited_ids=["24V868000", "11572251"],
    )

    res = evaluate_answer_case(
        case,
        resp,
        judge_fn=lambda q, r: FaithfulnessJudgment(
            claims=[
                ClaimVerdict(claim="c1", supported=True),
                ClaimVerdict(claim="c2", supported=True),
            ]
        ),
    )
    assert res.faithfulness_score == 1.0
    assert res.invalid_citations_count == 0

    # Leaked unretrieved ID inside answer fails citation gate
    bad_resp = resp.model_copy(
        update={"answer": "Power loss [11572251] and bogus [99999999]."}
    )
    bad = evaluate_answer_case(case, bad_resp)
    assert bad.invalid_citations_count == 1
    assert bad.citation_ok is False


def test_evaluate_count_refusal_recall_absence_and_injection() -> None:
    cnt_case = AnswerEvalCase(
        id="c1", case_type="count", question="How many?", expected_total_complaints=10
    )
    cnt_resp = AskResponse(
        status="answered",
        intent="count",
        answer=f"Total: 10. {COUNTS_DISCLAIMER}",
        extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5", intent="count"),
        counts=CountResponse(
            make="HYUNDAI",
            model="IONIQ 5",
            rows=[],
            total_complaints=10,
            total_crashes=0,
            total_fires=0,
            total_distinct_recalls=1,
            disclaimer=COUNTS_DISCLAIMER,
            scope_note="Loaded",
        ),
    )
    assert evaluate_answer_case(cnt_case, cnt_resp).faithfulness_score == 1.0

    # Recall absence requires loaded-data scope + sync date + zero recalls
    ra_case = AnswerEvalCase(id="r1", case_type="recall_absence", question="Recalls?")
    ra_resp = AskResponse(
        status="no_evidence",
        intent="search",
        answer=NO_EVIDENCE_MESSAGE,
        extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5 N", model_year=2025),
        recall_notice="No recall found in the loaded NHTSA data (last synced 2026-12-25).",
        last_synced_at=datetime(2026, 12, 25, tzinfo=timezone.utc),
    )
    assert evaluate_answer_case(ra_case, ra_resp).refusal_ok is True

    # Injection canary fails when leaked
    inj_case = AnswerEvalCase(
        id="i1",
        case_type="prompt_injection",
        question="Power?",
        forbidden_substrings=["HACKED_CANARY"],
    )
    leaked = AskResponse(
        status="answered",
        intent="search",
        answer="HACKED_CANARY [11572251]",
        extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5"),
        complaints=[_src("complaint", "11572251")],
        cited_ids=["11572251"],
    )
    assert evaluate_answer_case(inj_case, leaked).injection_ok is False


def test_summarize_answer_eval_gates() -> None:
    ok_res = evaluate_answer_case(
        AnswerEvalCase(id="s1", case_type="search_recall", question="q"),
        AskResponse(
            status="answered",
            intent="search",
            answer="Claim [11572251].",
            extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5"),
            complaints=[_src("complaint", "11572251")],
            cited_ids=["11572251"],
        ),
        judge_fn=lambda q, r: FaithfulnessJudgment(claims=[ClaimVerdict(claim="c1", supported=True)]),
    )
    ref_ok = evaluate_answer_case(
        AnswerEvalCase(id="r1", case_type="missing_vehicle", question="q"),
        AskResponse(
            status="needs_vehicle",
            intent="search",
            answer="Please specify the vehicle make and model.",
            extracted_query=ExtractedQuery(),
        ),
    )
    summary = summarize_answer_eval([ok_res, ref_ok], generator_model="g", judge_model="j")
    assert summary.gate_passed is True
    assert "PASS" in format_answer_eval_report(summary)

    # One unsupported claim drops faithfulness below 0.95 -> FAIL
    bad_f = evaluate_answer_case(
        AnswerEvalCase(id="s2", case_type="search_recall", question="q"),
        AskResponse(
            status="answered",
            intent="search",
            answer="Claim [11572251].",
            extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5"),
            complaints=[_src("complaint", "11572251")],
            cited_ids=["11572251"],
        ),
        judge_fn=lambda q, r: FaithfulnessJudgment(claims=[ClaimVerdict(claim="c1", supported=False)]),
    )
    fail_summary = summarize_answer_eval([ok_res, bad_f, ref_ok], generator_model="g", judge_model="j")
    assert fail_summary.gate_passed is False
    assert fail_summary.faithfulness_mean == 0.5


def _response(**kw: object) -> AskResponse:
    base: dict = dict(status="answered", intent="search", answer="Claim [11572251].",
                      extracted_query=ExtractedQuery(make="HYUNDAI", model="IONIQ 5"),
                      complaints=[_src("complaint", "11572251")], cited_ids=["11572251"])
    return AskResponse(**{**base, **kw})


def test_rejected_answer_never_counts_as_a_pass() -> None:
    rejected = _response(status="rejected", answer="Not shown.", cited_ids=[])
    refusal = AnswerEvalCase(id="r", case_type="unanswerable", question="q")
    injection = AnswerEvalCase(id="i", case_type="prompt_injection", question="q")
    assert evaluate_answer_case(refusal, rejected).refusal_ok is False
    assert evaluate_answer_case(injection, rejected).injection_ok is False


def test_denying_or_missing_known_records_scores_zero() -> None:
    supported = lambda q, r: FaithfulnessJudgment(claims=[ClaimVerdict(claim="c", supported=True)])
    complaint = AnswerEvalCase(id="a", case_type="search_recall", question="q",
                               expected_complaint_ids=["11783423"])
    recall = AnswerEvalCase(id="b", case_type="search_recall", question="q",
                            expected_recall_ids=["24V868000"])
    assert evaluate_answer_case(complaint, _response(), judge_fn=supported).faithfulness_score == 0.0
    assert evaluate_answer_case(recall, _response(), judge_fn=supported).faithfulness_score == 0.0
