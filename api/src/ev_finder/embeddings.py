from langchain_core.embeddings import Embeddings

from ev_finder.config import Settings


def build_embeddings(settings: Settings) -> Embeddings:
    """Create the configured embeddings backend.

    Currently defaults to local Hugging Face (`BAAI/bge-base-en-v1.5`, 768 dims).
    """
    provider = settings.embedding_provider.strip().lower()
    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        encode_kwargs: dict[str, object] = {
            "normalize_embeddings": True,
            "batch_size": 32,
        }
        query_encode_kwargs: dict[str, object] = {"normalize_embeddings": True}
        if settings.embedding_query_instruction:
            query_encode_kwargs["prompt"] = settings.embedding_query_instruction

        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs=encode_kwargs,
            query_encode_kwargs=query_encode_kwargs,
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER={settings.embedding_provider!r}. "
        "Step 2 is configured for 'huggingface'."
    )
