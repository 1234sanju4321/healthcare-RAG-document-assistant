"""Offline integration tests (no Groq key or model download needed).

Uses DeterministicFakeEmbedding + a stub LLM, so they validate the wiring:
PDF -> pages -> chunks -> FAISS -> retrieval -> prompt -> answer + sources.
Run:  pytest -q
"""
from pathlib import Path

import pytest
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from src.pdf_loader import PDFProcessingError, chunk_documents, extract_pages
from src.rag_chain import NOT_FOUND, RAGAssistant
from src.vector_store import add_to_store, search

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"
EMB = DeterministicFakeEmbedding(size=64)


@pytest.fixture(scope="module")
def store():
    s = None
    for pdf in sorted(SAMPLES.glob("*.pdf")):
        chunks = chunk_documents(extract_pages(pdf.read_bytes(), pdf.name))
        s = add_to_store(s, chunks, EMB)
    return s


def test_extract_pages_has_metadata():
    pdf = SAMPLES / "diabetes_guide.pdf"
    pages = extract_pages(pdf.read_bytes(), pdf.name)
    assert len(pages) == 3
    assert pages[0].metadata == {"source": "diabetes_guide.pdf", "page": 1}


def test_chunking_keeps_metadata():
    pdf = SAMPLES / "hypertension_guidelines.pdf"
    chunks = chunk_documents(extract_pages(pdf.read_bytes(), pdf.name), 200, 20)
    assert len(chunks) > 3
    assert all("page" in c.metadata and "chunk_id" in c.metadata for c in chunks)


def test_invalid_pdf_raises():
    with pytest.raises(PDFProcessingError):
        extract_pages(b"not a pdf", "bad.pdf")


def test_search_returns_scored_results(store):
    hits = search(store, "What is the HbA1c target?", k=3)
    assert len(hits) == 3
    assert all(0.0 <= score <= 1.0 for _, score in hits)


def test_end_to_end_with_stub_llm(store):
    llm = RunnableLambda(lambda _: "Aim for HbA1c below 7% (diabetes_guide.pdf, p. 2).")
    bot = RAGAssistant(store, llm=llm, min_similarity=0.0)
    resp = bot.ask("What is the HbA1c target?")
    assert resp.grounded and "7%" in resp.answer
    assert resp.sources and resp.sources[0].file.endswith(".pdf")


def test_no_relevant_context_skips_llm(store):
    def boom(_):
        raise AssertionError("LLM must not be called when no context is relevant")

    bot = RAGAssistant(store, llm=RunnableLambda(boom), min_similarity=0.99)
    resp = bot.ask("Who won the football world cup?")
    assert not resp.grounded and resp.sources == []
    assert NOT_FOUND in resp.answer


def test_empty_question_rejected(store):
    with pytest.raises(ValueError):
        RAGAssistant(store, llm=RunnableLambda(lambda _: "x")).ask("   ")
