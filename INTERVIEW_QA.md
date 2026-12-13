# Interview Questions & Answers

**1. Explain your RAG pipeline end to end.**
Ingestion: PDF -> page-wise text (pypdf) -> overlapping chunks -> embeddings (MiniLM) -> FAISS index with `{source, page}` metadata.
Query: embed the question -> top-k FAISS search -> filter by similarity threshold -> inject chunks into a strict prompt -> Groq LLM generates -> UI shows answer plus file/page sources.

**2. Why RAG instead of fine-tuning?**
Documents change often, fine-tuning is costly and bakes knowledge into weights without citations. RAG gives fresh data, traceable sources, no retraining, and lower hallucination risk, which matters in healthcare.

**3. Why chunk at 1000 chars with 150 overlap?**
Chunks must be small enough to be semantically focused and fit the embedding model's input (MiniLM truncates around 256 tokens), but large enough to hold a complete idea. Overlap prevents answers being cut at chunk boundaries. Both values are configurable and should be tuned with a retrieval eval set.

**4. Why `RecursiveCharacterTextSplitter`?**
It tries paragraph, then line, then sentence, then word separators, so chunks respect natural text boundaries before falling back to hard splits.

**5. Why FAISS, and what index type do you use?**
FAISS is a fast, free, in-process vector library. `FAISS.from_documents` uses `IndexFlatL2` (exact search). It is ideal at this scale (thousands of chunks). For millions of vectors I'd use IVF/HNSW indexes or a managed DB (Qdrant, pgvector, Pinecone).

**6. How do you get cosine similarity from FAISS L2 scores?**
I normalize embeddings to unit length. For unit vectors, `d^2 = 2 - 2cos`, so `cos = 1 - d^2/2`. FAISS returns squared L2, and I convert it to a 0-1 relevance score used for thresholding.

**7. How do you handle questions with no relevant context?**
A similarity threshold (`MIN_SIMILARITY`) gates retrieval. If no chunk passes, the app returns a fallback message and does not call the LLM. The prompt also instructs the model to answer with a fixed "not found" sentence if the context is insufficient. In that case sources are hidden.

**8. How do you reduce hallucinations?**
`temperature=0`, a context-only prompt with explicit refusal rules, retrieval threshold gating, inline citations, and returning the exact source chunks for verification.

**9. How are source citations produced?**
Page numbers are attached as metadata at extraction time, and the splitter propagates metadata to each chunk. At query time, the retrieved chunks' metadata is deduplicated by (file, page) and shown with a relevance score and snippet.

**10. Why Hugging Face embeddings and Groq?**
Embeddings run locally for free with no data leaving the machine (good for privacy). Groq offers a fast, free-tier LLM API with an OpenAI-style interface, and LangChain makes the LLM swappable.

**11. What is LCEL and where do you use it?**
LangChain Expression Language composes runnables with `|`. Here: `prompt | llm | StrOutputParser()`. It gives a uniform `invoke`, plus streaming and async support.

**12. What are the limitations and how would you improve it?**
No OCR for scanned PDFs, no persistent index, no chat memory, and no reranking. Improvements: OCR (Tesseract), save and load FAISS, hybrid BM25 + vector search, cross-encoder reranker, query rewriting for follow-ups, streaming, RAGAS evaluation, auth, and PHI/HIPAA controls.

**13. Healthcare-specific concerns?**
PHI privacy (local embeddings, avoid logging document text, use a compliant LLM provider/BAA in production), safety disclaimers, no diagnoses, and answers grounded and traceable to the source.

**14. How would you evaluate the system?**
Retrieval: recall@k / MRR on a labeled question-to-page set. Generation: faithfulness and answer relevance (RAGAS or LLM-as-judge) plus a no-answer test set to measure refusal accuracy.

**15. How do you scale this?**
Persist the index, move to a vector DB, process documents asynchronously, cache embeddings by file hash (already deduped via SHA-256), and put the API behind FastAPI with authentication.
