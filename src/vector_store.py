"""FAISS vector store helpers."""
from typing import List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def add_to_store(
    store: Optional[FAISS], chunks: List[Document], embeddings: Embeddings
) -> FAISS:
    """Create the FAISS index on first use, otherwise append new chunks."""
    if not chunks:
        raise ValueError("No chunks to index.")
    if store is None:
        return FAISS.from_documents(chunks, embeddings)
    store.add_documents(chunks)
    return store


def search(store: FAISS, query: str, k: int = 4) -> List[Tuple[Document, float]]:
    """Semantic search. Returns (chunk, cosine_similarity) sorted best-first.

    FAISS (IndexFlatL2) returns squared L2 distance. For unit vectors:
        d^2 = 2 - 2*cos  ->  cos = 1 - d^2 / 2
    """
    results = store.similarity_search_with_score(query, k=k)
    out = []
    for doc, dist in results:
        cos = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
        out.append((doc, cos))
    return sorted(out, key=lambda x: x[1], reverse=True)
