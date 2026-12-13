"""Streamlit UI for the Healthcare Document Assistant (RAG)."""
import hashlib

import streamlit as st

from src import config
from src.embeddings import get_embeddings
from src.pdf_loader import PDFProcessingError, chunk_documents, extract_pages
from src.rag_chain import LLMError, RAGAssistant
from src.vector_store import add_to_store

st.set_page_config(page_title="Healthcare Document Assistant", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1000px;}
    .hero {padding: 1rem 1.25rem; border-radius: 12px;
           background: linear-gradient(90deg,#0f766e,#0e7490); color: white; margin-bottom: 1rem;}
    .hero h1 {margin: 0; font-size: 1.7rem; color: white;}
    .hero p {margin: .25rem 0 0 0; opacity: .9;}
    </style>
    <div class="hero"><h1>🩺 Healthcare Document Assistant</h1>
    <p>Ask questions about your medical PDFs. Answers are grounded in your documents, with page-level sources.</p></div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def load_embeddings():
    return get_embeddings()


# ---------- Session state ----------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("vector_store", None)
st.session_state.setdefault("indexed", {})  # sha256 -> {name, pages, chunks}


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['file']}** · Page {s['page']} · relevance `{s['score']:.2f}`")
            st.text(s["snippet"])


def process_files(files):
    embeddings = load_embeddings()
    new_chunks, added = [], []
    for f in files:
        data = f.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if digest in st.session_state.indexed:
            st.info(f"'{f.name}' already indexed - skipped.")
            continue
        try:
            pages = extract_pages(data, f.name)
            chunks = chunk_documents(pages)
        except PDFProcessingError as e:
            st.error(str(e))
            continue
        new_chunks.extend(chunks)
        added.append((digest, f.name, len(pages), len(chunks)))

    if not new_chunks:
        return
    try:
        st.session_state.vector_store = add_to_store(
            st.session_state.vector_store, new_chunks, embeddings
        )
    except Exception as e:  # embedding / FAISS failure
        st.error(f"Indexing failed: {e}")
        return
    for digest, name, n_pages, n_chunks in added:
        st.session_state.indexed[digest] = {"name": name, "pages": n_pages, "chunks": n_chunks}
    st.success(f"Indexed {len(added)} document(s), {len(new_chunks)} chunks.")


# ---------- Sidebar ----------
with st.sidebar:
    st.header("📄 Documents")
    uploaded = st.file_uploader("Upload healthcare PDFs", type=["pdf"], accept_multiple_files=True)
    if st.button("Process documents", type="primary", use_container_width=True):
        if not uploaded:
            st.warning("Upload at least one PDF first.")
        else:
            with st.spinner("Extracting, chunking and embedding..."):
                process_files(uploaded)

    if st.session_state.indexed:
        st.subheader("Indexed")
        for info in st.session_state.indexed.values():
            st.caption(f"✅ {info['name']} - {info['pages']} pages, {info['chunks']} chunks")

    st.divider()
    st.header("⚙️ Settings")
    env_key = config.get_groq_api_key()
    api_key = env_key
    if not env_key:
        api_key = st.text_input("Groq API key", type="password", help="Or set GROQ_API_KEY in .env")
    else:
        st.caption("🔑 Groq API key loaded from environment")
    model = st.text_input("Groq model", value=config.GROQ_MODEL)
    top_k = st.slider("Chunks retrieved (top-k)", 1, 10, config.TOP_K)
    min_sim = st.slider("Min. similarity", 0.0, 0.8, config.MIN_SIMILARITY, 0.05)

    if st.button("🗑️ Clear chat & index", use_container_width=True):
        st.session_state.messages = []
        st.session_state.vector_store = None
        st.session_state.indexed = {}
        st.rerun()

    st.caption("⚠️ For informational purposes only. Not medical advice.")

# ---------- Chat ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        render_sources(m.get("sources"))

if not st.session_state.vector_store:
    st.info("👈 Upload PDFs and click **Process documents** to get started.")

if question := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not st.session_state.vector_store:
            msg = "Please upload and process at least one PDF first."
            st.warning(msg)
        else:
            assistant = RAGAssistant(
                st.session_state.vector_store,
                api_key=api_key,
                model=model,
                top_k=top_k,
                min_similarity=min_sim,
            )
            try:
                with st.spinner("Searching documents and generating answer..."):
                    resp = assistant.ask(question)
                st.markdown(resp.answer)
                sources = [s.__dict__ for s in resp.sources]
                render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": resp.answer, "sources": sources}
                )
            except (LLMError, ValueError) as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Unexpected error: {e}")
