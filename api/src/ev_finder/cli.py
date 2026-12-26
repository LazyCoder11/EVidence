import argparse
import sys

from ev_finder.config import get_settings
from ev_finder.db import make_engine, make_session_factory
from ev_finder.loader import LoadSummary, SourceType, load_vehicle_year
from ev_finder.nhtsa_client import NhtsaClient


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ev-finder")
    sub = parser.add_subparsers(dest="command", required=True)

    load_p = sub.add_parser("load", help="Load NHTSA complaints and recalls into PostgreSQL")
    load_p.add_argument("--make", required=True, help="Vehicle make, e.g. HYUNDAI")
    load_p.add_argument(
        "--model",
        action="append",
        required=True,
        help="Exact NHTSA model name (repeatable), e.g. 'IONIQ 5'",
    )
    load_p.add_argument("--years", required=True, help="Year range or list, e.g. 2020-2025")
    load_p.add_argument(
        "--source",
        choices=("both", "complaint", "recall"),
        default="both",
        help="Which NHTSA endpoint(s) to load",
    )

    index_p = sub.add_parser("index", help="Embed and upsert loaded records into PGVectorStore")
    index_p.add_argument("--make", required=True, help="Vehicle make, e.g. HYUNDAI")
    index_p.add_argument(
        "--model",
        action="append",
        required=True,
        help="Exact NHTSA model name (repeatable), e.g. 'IONIQ 5'",
    )
    index_p.add_argument("--years", default=None, help="Optional year range or list, e.g. 2022-2025")
    index_p.add_argument("--batch-size", type=int, default=64, help="Embedding/upsert batch size")
    index_p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip document IDs already present in the vector table",
    )

    eval_p = sub.add_parser(
        "eval-retrieval", help="Evaluate retrieval against a golden JSONL set"
    )
    eval_p.add_argument("--golden", required=True, help="Path to golden JSONL file")
    eval_p.add_argument("--k", type=int, default=8, help="Cutoff k for recall@k and MRR")
    eval_p.add_argument(
        "--mode",
        choices=("bm25-hybrid", "hybrid"),
        default="bm25-hybrid",
        help="Retrieval pipeline to evaluate",
    )
    eval_p.add_argument("--output", default=None, help="Optional path to save JSON eval report")

    ans_p = sub.add_parser(
        "eval-answers", help="Run Step 5 answer eval (faithfulness, citations, refusals, injection)"
    )
    ans_p.add_argument("--cases", default="../evals/answer_eval.jsonl", help="Path to answer eval JSONL")
    ans_p.add_argument("--judge-model", default=None, help="Optional separate judge model name")
    ans_p.add_argument("--delay-seconds", type=float, default=1.0, help="Pause between cases for rate limits")
    ans_p.add_argument("--output", default=None, help="Optional path to save JSON eval report")
    return parser


def _cmd_load(args: argparse.Namespace) -> int:
    settings = get_settings()
    years = parse_years(args.years)
    sources: list[SourceType] = (
        ["complaint", "recall"] if args.source == "both" else [args.source]
    )

    engine = make_engine(settings.sqlalchemy_database_url)
    session_factory = make_session_factory(engine)
    results: list[LoadSummary] = []

    with NhtsaClient(
        base_url=settings.nhtsa_base_url,
        timeout_seconds=settings.nhtsa_timeout_seconds,
        max_retries=settings.nhtsa_max_retries,
    ) as client:
        for model in args.model:
            for year in years:
                for source in sources:
                    with session_factory() as session:
                        res = load_vehicle_year(
                            session,
                            client,
                            source_type=source,
                            make=args.make,
                            model=model,
                            model_year=year,
                        )
                    results.append(res)
                    err = f" error={res.error_message}" if res.error_message else ""
                    print(
                        f"{res.source_type:9s} | {res.make} {res.model} {res.model_year} | "
                        f"status={res.status:7s} count={res.record_count:4d} "
                        f"http={res.http_status}{err}",
                        flush=True,
                    )

    errors = [r for r in results if r.status == "error"]
    print(
        f"Done: {len(results)} jobs, {len(errors)} errors, "
        f"total records processed={sum(r.record_count for r in results)}"
    )
    return 1 if errors else 0


def _cmd_index(args: argparse.Namespace) -> int:
    from ev_finder.embeddings import build_embeddings
    from ev_finder.vector_store import (
        batch_upsert_documents,
        build_documents_from_db,
        build_pg_engine,
        ensure_vector_table,
    )

    settings = get_settings()
    years = parse_years(args.years) if args.years else None

    sync_engine = make_engine(settings.sqlalchemy_database_url)
    pg_engine = build_pg_engine(settings.asyncpg_database_url)
    ensure_vector_table(
        pg_engine,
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
    for model in args.model:
        with session_factory() as session:
            docs = build_documents_from_db(
                session, make=args.make, model=model, years=years
            )
        count = batch_upsert_documents(
            sync_engine,
            embedding_service,
            table_name=settings.vector_table_name,
            documents=docs,
            batch_size=args.batch_size,
            skip_existing=args.skip_existing,
        )
        total += count
        print(
            f"indexed | {args.make.strip().upper()} {model.strip().upper()} | "
            f"table={settings.vector_table_name} docs={count}",
            flush=True,
        )

    print(f"Done indexing: {total} document chunks upserted into {settings.vector_table_name}")
    return 0


def _cmd_eval_retrieval(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from ev_finder.embeddings import build_embeddings
    from ev_finder.eval_retrieval import (
        GoldenItem,
        evaluate_retrieval,
        format_eval_report,
        load_golden_jsonl,
    )
    from ev_finder.retrieval import bm25_hybrid_search, hybrid_search
    from ev_finder.vector_store import build_pg_engine, open_vector_store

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

    if args.mode == "hybrid":
        pg_engine = build_pg_engine(settings.asyncpg_database_url)
        store = open_vector_store(
            pg_engine, embedding_service, table_name=settings.vector_table_name
        )

        def retriever(item: GoldenItem, fetch_k: int) -> list:
            return hybrid_search(
                store,
                item.question,
                make=item.make,
                model=item.model,
                model_year=item.model_year,
                source_type=item.source_type,
                component=item.component,
                table_name=settings.vector_table_name,
                k=fetch_k,
            )
    else:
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
    from pathlib import Path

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
    if args.command == "load":
        return _cmd_load(args)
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
