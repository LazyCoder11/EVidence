from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


def normalize_database_url(url: str) -> str:
    """Ensure SQLAlchemy uses psycopg v3 and works with Neon pooled endpoints."""
    parts = urlsplit(url)
    scheme = parts.scheme
    if scheme in ("postgres", "postgresql"):
        scheme = "postgresql+psycopg"

    query_items = parse_qsl(parts.query, keep_blank_values=True)
    host = parts.hostname or ""
    if "-pooler." in host:
        query_items = [(k, v) for k, v in query_items if k != "channel_binding"]

    return urlunsplit(
        (scheme, parts.netloc, parts.path, urlencode(query_items), parts.fragment)
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = ""
    nhtsa_base_url: str = "https://api.nhtsa.gov"
    nhtsa_timeout_seconds: float = 20.0
    nhtsa_max_retries: int = 3

    embedding_provider: str = "huggingface"
    embedding_model_name: str = "BAAI/bge-base-en-v1.5"
    embedding_vector_size: int = 768
    embedding_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )
    vector_table_name: str = "ev_documents"
    hybrid_dense_weight: float = 0.3
    hybrid_bm25_weight: float = 0.7
    groq_api_key: str = ""
    chat_model_name: str = "openai/gpt-oss-120b"
    # Tried in order when the main model fails. Groq counts its daily limit per model.
    chat_fallback_model_names: str = "openai/gpt-oss-20b,qwen/qwen3.8-27b"

    @property
    def sqlalchemy_database_url(self) -> str:
        if not self.database_url:
            raise ValueError("DATABASE_URL is not set.")
        return normalize_database_url(self.database_url)


def get_settings() -> Settings:
    return Settings()
