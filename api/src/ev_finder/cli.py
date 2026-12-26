import argparse
import sys
from pathlib import Path

from ev_finder.config import get_settings
from ev_finder.db import make_engine, make_session_factory
from ev_finder.loader import LoadSummary
from ev_finder.nhtsa_client import NhtsaClient
from ev_finder.vehicles import VEHICLES, Vehicle, find_vehicles


def parse_years(raw: str) -> list[int]:
    years: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start > end:
                raise ValueError(f"Invalid year range: {token}")
            years.extend(range(start, end + 1))
        else:
            years.append(int(token))
    if not years:
        raise ValueError("No years provided.")
    return sorted(set(years))


def _car(name: str) -> Vehicle:
    found = find_vehicles(name)
    if len(found) != 1:
        covered = ", ".join(v.model for v in VEHICLES)
        raise argparse.ArgumentTypeError(f"unknown car {name!r}; choose from {covered}")
    return found[0]


def _add_car_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--car", action="append", type=_car, help="Repeatable, e.g. 'Ioniq 5'; default: all cars"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ev-finder")
    sub = parser.add_subparsers(dest="command", required=True)

    sync_p = sub.add_parser("sync", help="Load the latest complaints and recalls from NHTSA")
    _add_car_option(sync_p)
    sync_p.add_argument("--years", default=None, help="Year range or list; default: every year")

    index_p = sub.add_parser("index", help="Update the search table from the loaded records")
    _add_car_option(index_p)
    index_p.add_argument("--batch-size", type=int, default=64, help="Embedding/upsert batch size")
    index_p.add_argument(
        "--all", action="store_true", help="Also redo records whose text has not changed"
    )

    files_p = sub.add_parser("load-files", help="Load downloaded NHTSA bulletin and investigation zips")
    files_p.add_argument("--bulletins", nargs="+", type=Path, default=[], help="Give every bulletin zip")
    files_p.add_argument("--investigations", type=Path, default=None)

    sub.add_parser("coverage", help="Compare the database with what NHTSA last returned")

    eval_p = sub.add_parser(
        "eval-retrieval", help="Evaluate retrieval against a golden JSONL set"
    )
    eval_p.add_argument("--golden", required=True, help="Path to golden JSONL file")
    eval_p.add_argument("--k", type=int, default=8, help="Cutoff k for recall@k and MRR")
    eval_p.add_argument("--output", default=None, help="Optional path to save JSON eval report")

    ans_p = sub.add_parser(
        "eval-answers", help="Run Step 5 answer eval (faithfulness, citations, refusals, injection)"
    )
    ans_p.add_argument("--cases", default="../evals/answer_eval.jsonl", help="Path to answer eval JSONL")
    ans_p.add_argument("--judge-model", default=None, help="Optional separate judge model name")
    ans_p.add_argument("--delay-seconds", type=float, default=1.0, help="Pause between cases for rate limits")
    ans_p.add_argument("--output", default=None, help="Optional path to save JSON eval report")
    return parser


def _cmd_sync(args: argparse.Namespace) -> int:
    from ev_finder.sync import sync_cars

    settings = get_settings()
    session_factory = make_session_factory(make_engine(settings.sqlalchemy_database_url))

    def _show(r: LoadSummary) -> None:
        note = r.error_message or r.warning
        print(
            f"{r.source_type:9s} | {r.model_year} {r.make} {r.model} | {r.status:7s} "
            f"{r.record_count:4d}" + (f" | {note}" if note else ""),
            flush=True,
        )

    with NhtsaClient(
        base_url=settings.nhtsa_base_url,
        timeout_seconds=settings.nhtsa_timeout_seconds,
        max_retries=settings.nhtsa_max_retries,
    ) as client:
        results = sync_cars(
            session_factory,
            client,
            args.car or VEHICLES,
            years=parse_years(args.years) if args.years else None,
            on_result=_show,
        )

    problems = [r for r in results if r.status == "error" or r.warning]
    print(f"Done: {len(results)} checks, {len(problems)} need attention")
    for r in problems:
        _show(r)
    return 1 if problems else 0


def _cmd_load_files(args: argparse.Namespace) -> int:
    from ev_finder.bulletins import FileLoadResult, load_bulletins, load_investigations

    session_factory = make_session_factory(make_engine(get_settings().sqlalchemy_database_url))

    def _show(kind: str, r: FileLoadResult) -> None:
        cars = ", ".join(f"{model} {n}" for model, n in r.per_car.items())
        print(f"{kind}: {r.documents} loaded ({cars}); {r.skipped_unknown_year} rows without a year")

    with session_factory() as session:
        if args.bulletins:
            _show("bulletins", load_bulletins(session, args.bulletins))
        if args.investigations:
            _show("investigations", load_investigations(session, args.investigations))
    return 0


def _cmd_coverage() -> int:
    from ev_finder.sync import coverage_rows

    with make_session_factory(make_engine(get_settings().sqlalchemy_database_url))() as session:
        rows = coverage_rows(session)
    for r in rows:
        flag = "" if r.ok else "  <-- check"
        print(
            f"{r.source_type:13s} | {r.model_year} {r.model:9s} | NHTSA {r.reported:4d} | "
            f"stored {r.stored:4d}{flag}"
        )
    bad = sum(not r.ok for r in rows)
    print(f"{len(rows)} car-years checked, {bad} do not match")
    return 1 if bad or not rows else 0


def _cmd_index(args: argparse.Namespace) -> int:
    from ev_finder.embeddings import build_embeddings
    from ev_finder.vector_store import (
        batch_upsert_documents,
        build_documents_from_db,
        check_vector_table,
        delete_stale_documents,
    )

    settings = get_settings()
    sync_engine = make_engine(settings.sqlalchemy_database_url)
    check_vector_table(
        sync_engine,
        table_name=settings.vector_table_name,
        vector_size=settings.embedding_vector_size,
    )

    print(
        f"Loading embeddings: provider={settings.embedding_provider} "
        f"model={settings.embedding_model_name} dim={settings.embedding_vector_size}",
        flush=True,
    )
    embedding_service = build_embeddings(settings)
    session_factory = make_session_factory(sync_engine)

    total = 0
    for car in args.car or VEHICLES:
        with session_factory() as session:
            docs = build_documents_from_db(session, make=car.make, model=car.model)
        count = batch_upsert_documents(
            sync_engine,
            embedding_service,
            table_name=settings.vector_table_name,
            documents=docs,
            batch_size=args.batch_size,
            skip_existing=not args.all,
        )
        removed = delete_stale_documents(
            sync_engine,
            table_name=settings.vector_table_name,
            make=car.make,
            model=car.model,
            documents=docs,
        )
        total += count
        print(f"indexed | {car.make} {car.model} | {count} updated, {removed} removed", flush=True)

    print(f"Done indexing: {total} document chunks upserted into {settings.vector_table_name}")
    return 0


def _cmd_eval_retrieval(args: argparse.Namespace) -> int:
    import json

    from ev_finder.embeddings import build_embeddings
    from ev_finder.eval_retrieval import (
        GoldenItem,
        evaluate_retrieval,
        format_eval_report,
        load_golden_jsonl,
    )
    from ev_finder.retrieval import bm25_hybrid_search

    golden_path = Path(args.golden)
    items = load_golden_jsonl(golden_path)
    if not items:
        print(
            f"No labeled items found in {golden_path}. "
            "Review evals/candidates_for_review.md and promote human-labeled rows first."
        )
        return 1

    settings = get_settings()
    embedding_service = build_embeddings(settings)

    sync_engine = make_engine(settings.sqlalchemy_database_url)

    def retriever(item: GoldenItem, fetch_k: int) -> list:
        return bm25_hybrid_search(
            sync_engine,
            embedding_service,
            item.question,
            make=item.make,
            model=item.model,
            model_year=item.model_year,
            source_type=item.source_type,
            component=item.component,
            table_name=settings.vector_table_name,
            k=fetch_k,
            dense_weight=settings.hybrid_dense_weight,
            bm25_weight=settings.hybrid_bm25_weight,
        )

    summary = evaluate_retrieval(items, retriever, k=args.k)
    print(format_eval_report(summary))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved report to {out_path}")

    return 0 if summary.gate_passed else 1


def _cmd_eval_answers(args: argparse.Namespace) -> int:
    import json

    from ev_finder.embeddings import build_embeddings
    from ev_finder.eval_answers import (
        format_answer_eval_report,
        load_answer_eval_jsonl,
        make_llm_faithfulness_judge,
        run_answer_eval,
    )
    from ev_finder.qa_schemas import ExtractedQuery
    from ev_finder.qa_service import (
        LangChainAnswerGenerator,
        LangChainQueryExtractor,
        build_chat_model,
    )
    from ev_finder.retrieval import bm25_hybrid_search

    settings = get_settings()
    cases = load_answer_eval_jsonl(Path(args.cases))
    gen_model = build_chat_model(settings)
    judge_model_name = args.judge_model or settings.chat_model_name
    judge_settings = settings.model_copy(update={"chat_model_name": judge_model_name})
    judge_llm = build_chat_model(judge_settings)

    sync_engine = make_engine(settings.sqlalchemy_database_url)
    embeddings = build_embeddings(settings)

    def retriever(extracted: ExtractedQuery, question: str) -> list:
        assert extracted.make is not None and extracted.model is not None
        return bm25_hybrid_search(
            sync_engine,
            embeddings,
            question,
            make=extracted.make,
            model=extracted.model,
            model_year=extracted.model_year,
            source_type="complaint",
            component=extracted.component,
            table_name=settings.vector_table_name,
            k=8,
            dense_weight=settings.hybrid_dense_weight,
            bm25_weight=settings.hybrid_bm25_weight,
        )

    summary = run_answer_eval(
        cases,
        session_factory=make_session_factory(sync_engine),
        extractor=LangChainQueryExtractor(gen_model),
        generator=LangChainAnswerGenerator(gen_model),
        base_retriever=retriever,
        judge_fn=make_llm_faithfulness_judge(judge_llm),
        generator_model=settings.chat_model_name,
        judge_model=judge_model_name,
        delay_seconds=args.delay_seconds,
    )

    print("\n" + format_answer_eval_report(summary))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")
        print(f"\nSaved report to {out_path}")

    return 0 if summary.gate_passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "sync":
        return _cmd_sync(args)
    if args.command == "load-files":
        return _cmd_load_files(args)
    if args.command == "coverage":
        return _cmd_coverage()
    if args.command == "index":
        return _cmd_index(args)
    if args.command == "eval-retrieval":
        return _cmd_eval_retrieval(args)
    if args.command == "eval-answers":
        return _cmd_eval_answers(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
