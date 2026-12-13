"""PDF text extraction (page-aware) and chunking."""
import io
import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src import config

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Raised when a PDF cannot be read or has no extractable text."""


def extract_pages(file_bytes: bytes, filename: str) -> List[Document]:
    """Extract text page by page. Each Document keeps {source, page} metadata."""
    if len(file_bytes) > config.MAX_FILE_MB * 1024 * 1024:
        raise PDFProcessingError(f"'{filename}' exceeds {config.MAX_FILE_MB} MB limit.")
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:
                ok = 0
            if not ok:
                raise PDFProcessingError(f"'{filename}' is password-protected.")
        docs: List[Document] = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_no},
                    )
                )
    except PDFProcessingError:
        raise
    except Exception as exc:  # corrupt / unsupported PDF
        logger.exception("Failed to read %s", filename)
        raise PDFProcessingError(f"Could not read '{filename}': {exc}") from exc

    if not docs:
        raise PDFProcessingError(
            f"No extractable text in '{filename}'. It may be a scanned image PDF (OCR not supported)."
        )
    return docs


def chunk_documents(
    docs: List[Document],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> List[Document]:
    """Split page documents into overlapping chunks; metadata is inherited."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks
