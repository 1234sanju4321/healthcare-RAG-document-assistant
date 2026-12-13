"""Hugging Face embedding model (runs locally, free, no API key)."""
from langchain_huggingface import HuggingFaceEmbeddings

from src import config


def get_embeddings() -> HuggingFaceEmbeddings:
    # normalize_embeddings=True -> unit vectors, so L2 distance maps to cosine similarity.
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
