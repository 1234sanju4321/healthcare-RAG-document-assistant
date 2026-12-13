"""Retrieval-Augmented Generation chain: retrieve -> build context -> Groq LLM."""
import logging
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src import config
from src.vector_store import search

logger = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find relevant information about that in the uploaded documents."

SYSTEM_PROMPT = """You are a Healthcare Document Assistant. Answer the user's question \
using ONLY the context excerpts below.

Rules:
1. Use only the provided context. Do not use outside knowledge or guess.
2. If the context does not contain the answer, reply exactly: __NOT_FOUND__
3. Be concise and accurate. Use bullet points for lists.
4. Cite sources inline like (file.pdf, p. 3).
5. Do not give personal diagnoses or treatment instructions beyond what the context states; \
remind the user to consult a qualified clinician when appropriate.

Context:
{context}""".replace("__NOT_FOUND__", NOT_FOUND)


class LLMError(Exception):
    """User-friendly error raised when the LLM call fails."""


@dataclass
class Source:
    file: str
    page: int
    score: float
    snippet: str


@dataclass
class RAGResponse:
    answer: str
    sources: List[Source] = field(default_factory=list)
    grounded: bool = True


def _friendly_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if "401" in msg or "invalid api key" in msg or "invalid_api_key" in msg:
        return "Invalid Groq API key. Check your key and try again."
    if "429" in msg or "rate limit" in msg:
        return "Groq rate limit reached. Wait a few seconds and retry."
    if "model" in msg and ("decommission" in msg or "not found" in msg or "does not exist" in msg):
        return "The selected Groq model is unavailable. Set GROQ_MODEL to a current model (see console.groq.com/docs/models)."
    if "connection" in msg or "timeout" in msg or "timed out" in msg:
        return "Network error while contacting Groq. Check your internet connection."
    return f"LLM request failed: {exc}"


class RAGAssistant:
    def __init__(
        self,
        vector_store: FAISS,
        api_key: str = "",
        model: str = config.GROQ_MODEL,
        top_k: int = config.TOP_K,
        min_similarity: float = config.MIN_SIMILARITY,
        llm=None,  # injectable for tests
    ):
        self.vector_store = vector_store
        self.api_key = api_key
        self.model = model
        self.top_k = top_k
        self.min_similarity = min_similarity
        self._llm = llm

    def _get_llm(self):
        if self._llm is None:
            if not self.api_key:
                raise LLMError("Groq API key missing. Add it to .env or paste it in the sidebar.")
            from langchain_groq import ChatGroq

            self._llm = ChatGroq(
                model=self.model, api_key=self.api_key, temperature=0, max_tokens=1024
            )
        return self._llm

    @staticmethod
    def _format_context(hits) -> str:
        return "\n\n".join(
            f"[Source: {d.metadata.get('source')} | Page {d.metadata.get('page')}]\n{d.page_content}"
            for d, _ in hits
        )

    @staticmethod
    def _build_sources(hits) -> List[Source]:
        best = {}
        for d, score in hits:
            key = (d.metadata.get("source"), d.metadata.get("page"))
            if key not in best or score > best[key].score:
                snippet = d.page_content.strip().replace("\n", " ")
                best[key] = Source(key[0], key[1], score, snippet[:350] + ("..." if len(snippet) > 350 else ""))
        return sorted(best.values(), key=lambda s: s.score, reverse=True)

    def ask(self, question: str) -> RAGResponse:
        question = (question or "").strip()
        if not question:
            raise ValueError("Please enter a question.")

        hits = search(self.vector_store, question, k=self.top_k)
        relevant = [(d, s) for d, s in hits if s >= self.min_similarity]
        logger.info("Query=%r | retrieved=%d | relevant=%d", question, len(hits), len(relevant))

        # No relevant context -> do NOT call the LLM (prevents hallucination, saves tokens).
        if not relevant:
            return RAGResponse(
                answer=NOT_FOUND + " Try rephrasing your question or uploading a more relevant document.",
                sources=[],
                grounded=False,
            )

        prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
        chain = prompt | self._get_llm() | StrOutputParser()
        try:
            answer = chain.invoke({"context": self._format_context(relevant), "question": question})
        except LLMError:
            raise
        except Exception as exc:
            logger.exception("LLM call failed")
            raise LLMError(_friendly_error(exc)) from exc

        grounded = NOT_FOUND not in answer
        return RAGResponse(
            answer=answer.strip(),
            sources=self._build_sources(relevant) if grounded else [],
            grounded=grounded,
        )
