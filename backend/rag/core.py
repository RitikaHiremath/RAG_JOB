"""
RAG Core: Document ingestion, chunking, embedding, and retrieval.
Supports PDF, TXT, DOCX uploads for job descriptions and resumes.
"""

import os
import uuid
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.document_loaders import Docx2txtLoader
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Embedding model — free, runs locally (no API key needed)
# ---------------------------------------------------------------------------
_embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _embed_model.encode(texts, convert_to_numpy=True).tolist()


# ---------------------------------------------------------------------------
# Chroma client
# ---------------------------------------------------------------------------
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

_chroma_client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=Settings(anonymized_telemetry=False),
)

JD_COLLECTION = "job_descriptions"
RESUME_COLLECTION = "resumes"


def _get_or_create(name: str):
    return _chroma_client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------
def load_document(file_path: str) -> str:
    """Load text from PDF, TXT, or DOCX."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        pages = loader.load()
        return "\n".join(p.page_content for p in pages)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
        return "\n".join(d.page_content for d in docs)
    else:  # .txt or fallback
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
def ingest_job_description(
    file_path: str,
    company: str = "Unknown",
    role: str = "Unknown",
    doc_id: Optional[str] = None,
) -> str:
    """Chunk and embed a JD into Chroma. Returns the doc_id."""
    collection = _get_or_create(JD_COLLECTION)
    doc_id = doc_id or str(uuid.uuid4())
    text = load_document(file_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = splitter.split_text(text)

    embeddings = embed_texts(chunks)
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "company": company, "role": role, "chunk": i}
                 for i in range(len(chunks))]

    collection.add(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)
    return doc_id


def ingest_resume(file_path: str, doc_id: Optional[str] = None) -> str:
    """Chunk and embed a resume. Returns doc_id."""
    collection = _get_or_create(RESUME_COLLECTION)
    doc_id = doc_id or "resume_current"
    text = load_document(file_path)

    # Delete old resume if same doc_id
    try:
        existing = collection.get(where={"doc_id": doc_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
    except Exception:
        pass

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_text(text)

    embeddings = embed_texts(chunks)
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"doc_id": doc_id, "chunk": i} for i in range(len(chunks))]

    collection.add(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)
    return doc_id


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
def retrieve_jd_chunks(query: str, n_results: int = 6, company: Optional[str] = None) -> list[dict]:
    """Retrieve top JD chunks relevant to a query."""
    collection = _get_or_create(JD_COLLECTION)
    query_embedding = embed_texts([query])[0]

    where = {"company": company} if company else None
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count() or 1),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "metadata": meta, "relevance": round(1 - dist, 3)})
    return chunks


def retrieve_resume_chunks(query: str, n_results: int = 4) -> list[dict]:
    """Retrieve top resume chunks relevant to a query."""
    collection = _get_or_create(RESUME_COLLECTION)
    if collection.count() == 0:
        return []
    query_embedding = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({"text": doc, "metadata": meta, "relevance": round(1 - dist, 3)})
    return chunks


def list_ingested_jds() -> list[dict]:
    """Return list of unique JDs stored in Chroma."""
    collection = _get_or_create(JD_COLLECTION)
    if collection.count() == 0:
        return []
    results = collection.get(include=["metadatas"])
    seen = {}
    for meta in results["metadatas"]:
        doc_id = meta.get("doc_id", "")
        if doc_id not in seen:
            seen[doc_id] = {"doc_id": doc_id, "company": meta.get("company", ""), "role": meta.get("role", "")}
    return list(seen.values())
