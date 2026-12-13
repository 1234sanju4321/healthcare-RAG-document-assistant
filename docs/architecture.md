# Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (on 'Process documents')"]
        A[Healthcare PDFs] --> B[pypdf: page-wise text extraction]
        B --> C[RecursiveCharacterTextSplitter<br/>1000 chars / 150 overlap]
        C --> D[HF Embeddings<br/>all-MiniLM-L6-v2, normalized]
        D --> E[(FAISS index<br/>vectors + source/page metadata)]
    end
    subgraph Query["Query (per chat message)"]
        Q[User question] --> QE[Embed query]
        QE --> S[FAISS top-k similarity search]
        E --> S
        S --> F{Any chunk with<br/>cosine >= threshold?}
        F -- No --> N[Fallback: 'not found in documents'<br/>LLM NOT called]
        F -- Yes --> P[Prompt = rules + context + question]
        P --> L[Groq LLM via LangChain LCEL]
        L --> R[Answer + deduped sources<br/>file name, page, score, snippet]
    end
    R --> UI[Streamlit chat UI]
    N --> UI
```

## Module map

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state, upload and chat flow |
| `src/pdf_loader.py` | PDF -> page Documents -> chunks (metadata preserved) |
| `src/embeddings.py` | Hugging Face embedding model (local, CPU) |
| `src/vector_store.py` | FAISS create/append + similarity search (cosine conversion) |
| `src/rag_chain.py` | Retrieval gate, prompt, Groq LLM chain, sources, error mapping |
| `src/config.py` | Env-driven settings; API key read from environment only |
