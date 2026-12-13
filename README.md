# 🩺 Healthcare Document Assistant (RAG)

Upload healthcare PDFs and chat with them. Answers are generated **only from your documents**, with **file name + page** citations.

**Stack:** Python · LangChain · Hugging Face Embeddings (`all-MiniLM-L6-v2`) · FAISS · Groq LLM · Streamlit

## Features
- Multi-PDF upload, page-aware text extraction, overlapping chunking
- Local embeddings + FAISS semantic search (cosine-scored, top-k)
- Context-grounded answers via LangChain LCEL + Groq
- Sources panel: file, page, relevance score, snippet
- Graceful handling: empty/scanned/corrupt PDFs, duplicate uploads, missing/invalid API key, rate limits, and **no relevant context** (LLM not called)

## Architecture
```mermaid
flowchart LR
    A[PDFs] --> B[pypdf extract by page] --> C[Chunk 1000/150] --> D[HF embeddings] --> E[(FAISS)]
    Q[Question] --> QE[Embed] --> S[Top-k search]
    E --> S --> F{Relevant?}
    F -- No --> N[Fallback, no LLM call]
    F -- Yes --> P[Prompt + context] --> L[Groq LLM] --> R[Answer + sources]
    R --> UI[Streamlit chat]
    N --> UI
```
More detail: [docs/architecture.md](docs/architecture.md)

## Project structure
```
healthcare-rag-assistant/
├── app.py                  # Streamlit UI
├── src/
│   ├── config.py           # env-based settings
│   ├── pdf_loader.py       # extraction + chunking
│   ├── embeddings.py       # HF embeddings
│   ├── vector_store.py     # FAISS + search
│   └── rag_chain.py        # retrieval gate + prompt + Groq
├── tests/                  # offline tests + sample PDF generator
├── sample_docs/            # 2 synthetic sample PDFs
├── docs/architecture.md
├── INTERVIEW_QA.md
├── requirements.txt  .env.example  .gitignore
```

## Setup & run
Requires Python 3.10+ and a free Groq key from https://console.groq.com/keys

```bash
# 1. Create environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install (optional: CPU-only torch is much smaller)
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Configure key (never committed)
cp .env.example .env               # Windows: copy .env.example .env
# edit .env -> GROQ_API_KEY=...

# 4. Run
streamlit run app.py
```
The first run downloads the ~90 MB embedding model. Open http://localhost:8501.

> If Groq retires the default model, set `GROQ_MODEL` in `.env` (see https://console.groq.com/docs/models).

## Sample testing
1. Run `pytest -q` (offline wiring tests: no key or model download needed).
2. In the app, upload `sample_docs/diabetes_guide.pdf` and `sample_docs/hypertension_guidelines.pdf`, click **Process documents**.
3. Try these:

| Question | Expected |
|---|---|
| What is the HbA1c target for most adults? | Below 7%, diabetes_guide.pdf p.2 |
| What is the first-line medication for type 2 diabetes? | Metformin, diabetes_guide.pdf p.3 |
| What is the rule of 15? | 15 g carbs, recheck after 15 min, p.3 |
| What blood pressure is Stage 2 hypertension? | 140/90 mmHg or higher, hypertension_guidelines.pdf p.1 |
| How much sodium per day should I limit? | Under 2,300 mg, ideally 1,500 mg, p.2 |
| Who won the football world cup? | "Couldn't find relevant information", no sources |

Error cases: upload a non-PDF renamed to `.pdf`, a scanned PDF, or use a wrong API key to see friendly errors.
Regenerate samples: `python tests/make_sample_pdfs.py`.

## Configuration
Set via `.env` or the sidebar: `GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_SIMILARITY`.
If good questions return "not found", lower **Min. similarity** (e.g. 0.15).

## Push to GitHub
```bash
git init
git add .
git status                         # confirm .env is NOT listed
git commit -m "feat: healthcare RAG document assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/healthcare-rag-assistant.git
git push -u origin main
```

## Limitations / next steps
No OCR for scanned PDFs · index is in-memory (rebuilt each session) · no chat memory · no reranker. See [INTERVIEW_QA.md](INTERVIEW_QA.md) for improvement ideas.

## Disclaimer
Educational project. Not medical advice; not for clinical decision-making.
