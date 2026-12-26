from collections.abc import Generator
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from ev_finder.config import get_settings
from ev_finder.db import make_engine, make_session_factory
from ev_finder.embeddings import build_embeddings
from ev_finder.qa_schemas import AskRequest, AskResponse, ExtractedQuery
from ev_finder.qa_service import (
    AnswerGenerator,
    LangChainAnswerGenerator,
    LangChainQueryExtractor,
    LLMUnavailableError,
    MissingLLMConfigError,
    QueryExtractor,
    RetrieverFn,
    answer_question,
    build_chat_models,
)
from ev_finder.retrieval import bm25_hybrid_search

app = FastAPI(title="EVidence API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(MissingLLMConfigError)
def _missing_llm_handler(_request: Request, exc: MissingLLMConfigError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(LLMUnavailableError)
def _llm_unavailable_handler(_request: Request, exc: LLMUnavailableError) -> JSONResponse:
    return JSONResponse(
        status_code=429 if exc.rate_limited else 503, content={"detail": str(exc)}
    )


@lru_cache(maxsize=1)
def _get_engine() -> Any:
    return make_engine(get_settings().sqlalchemy_database_url)


@lru_cache(maxsize=1)
def _get_embeddings() -> Any:
    return build_embeddings(get_settings())


def get_db() -> Generator[Session, None, None]:
    session_factory = make_session_factory(_get_engine())
    with session_factory() as session:
        yield session


def get_extractor() -> QueryExtractor:
    return LangChainQueryExtractor(*build_chat_models(get_settings()))


def get_generator() -> AnswerGenerator:
    return LangChainAnswerGenerator(*build_chat_models(get_settings()))


def get_retriever() -> RetrieverFn:
    settings = get_settings()
    engine = _get_engine()
    embeddings = _get_embeddings()

    def _retrieve(extracted: ExtractedQuery, question: str) -> list:
        assert extracted.make is not None and extracted.model is not None
        return bm25_hybrid_search(
            engine,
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

    return _retrieve


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/vehicles")
def list_vehicles(session: Session = Depends(get_db)) -> dict[str, Any]:
    rows = session.execute(
        text(
            """
            WITH v_years AS (
                SELECT make, model, model_year FROM complaints
                UNION
                SELECT make, model, model_year FROM recall_vehicles
            ),
            y_agg AS (
                SELECT make, model,
                       ARRAY_AGG(DISTINCT model_year ORDER BY model_year) AS years
                FROM v_years
                GROUP BY make, model
            ),
            c_agg AS (
                SELECT make, model,
                       COUNT(DISTINCT odi_number) AS complaint_count
                FROM complaints
                GROUP BY make, model
            ),
            r_agg AS (
                SELECT make, model,
                       COUNT(DISTINCT campaign_number) AS recall_count
                FROM recall_vehicles
                GROUP BY make, model
            ),
            s_agg AS (
                SELECT make, model,
                       MAX(finished_at) AS last_synced_at
                FROM sync_runs
                WHERE status IN ('success', 'empty')
                  AND source_type IN ('complaint', 'recall')
                GROUP BY make, model
            )
            SELECT y.make, y.model, y.years,
                   COALESCE(c.complaint_count, 0) AS complaint_count,
                   COALESCE(r.recall_count, 0) AS recall_count,
                   s.last_synced_at
            FROM y_agg y
            LEFT JOIN c_agg c ON c.make = y.make AND c.model = y.model
            LEFT JOIN r_agg r ON r.make = y.make AND r.model = y.model
            LEFT JOIN s_agg s ON s.make = y.make AND s.model = y.model
            ORDER BY y.make, y.model
            """
        )
    ).mappings().all()

    vehicles = [
        {
            "make": str(r["make"]),
            "model": str(r["model"]),
            "years": [int(y) for y in (r["years"] or [])],
            "complaint_count": int(r["complaint_count"]),
            "recall_count": int(r["recall_count"]),
            "last_synced_at": r["last_synced_at"].isoformat() if r["last_synced_at"] else None,
        }
        for r in rows
    ]
    latest = max((v["last_synced_at"] for v in vehicles if v["last_synced_at"]), default=None)
    return {"vehicles": vehicles, "last_synced_at": latest}


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    session: Session = Depends(get_db),
    extractor: QueryExtractor = Depends(get_extractor),
    generator: AnswerGenerator = Depends(get_generator),
    retriever: RetrieverFn = Depends(get_retriever),
) -> AskResponse:
    return answer_question(
        request,
        session=session,
        extractor=extractor,
        generator=generator,
        retriever=retriever,
    )
