from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))).resolve()
DB_DIR = Path(os.getenv("DB_DIR", str(PROJECT_ROOT / "db"))).resolve()
CHROMA_COLLECTION = "rag_documents"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
TOP_K = 5
FETCH_K = 12
MAX_CONTEXT_DOCS = 3
SNIPPET_CHARS = 500
MAX_ANSWER_CHARS = 1200


def _rag_provider() -> str:
    # Default to local-first so users don't get blocked by OpenAI billing.
    return os.getenv("RAG_PROVIDER", "ollama").strip().lower()


def _get_embeddings():
    provider = os.getenv("EMBEDDING_PROVIDER", "").strip().lower()
    if not provider:
        provider = "openai" if _rag_provider() == "openai" else "ollama"

    if provider == "openai":
        # Import lazily so OpenAI isn't required for local mode.
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings()
    if provider == "fastembed":
        from langchain_community.embeddings import FastEmbedEmbeddings

        model = os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")
        return FastEmbedEmbeddings(model_name=model)

    # Local embeddings via Ollama.
    model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return OllamaEmbeddings(model=model, base_url=base_url)


def _get_llm():
    provider = _rag_provider()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        return ChatOpenAI(model=model, temperature=0)
    if provider == "groq":
        from langchain_groq import ChatGroq

        model = os.getenv("GROQ_CHAT_MODEL", "llama-3.1-8b-instant")
        return ChatGroq(model=model, temperature=0)

    # Use a smaller default so first-time setup is fast.
    model = os.getenv("OLLAMA_CHAT_MODEL", "phi3")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model=model, temperature=0, base_url=base_url)


def _get_vectorstore() -> Chroma:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)

    embeddings = _get_embeddings()
    return Chroma(
        collection_name=CHROMA_COLLECTION,
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
    )


def _safe_filename(name: str) -> str:
    # Keep it simple: prevent path traversal and weird separators.
    return Path(name).name.replace("\\", "_").replace("/", "_")


def _load_documents(file_path: Path):
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError("Only PDF and TXT files are supported.")
    return loader.load()


def _split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]{3,}", (text or "").lower()))


def _chunk_relevance_score(query: str, text: str) -> int:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0
    t_tokens = _tokenize(text)
    return len(q_tokens.intersection(t_tokens))


def _trim_answer(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= MAX_ANSWER_CHARS:
        return text
    return text[:MAX_ANSWER_CHARS].rstrip() + "…"


def process_document(file_path: str) -> Dict[str, Any]:
    """
    Load a PDF/TXT, attach required metadata, chunk, embed, store in Chroma, persist.
    Duplicate-safe: re-uploads replace existing chunks for the same filename.
    """
    path = Path(file_path).resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    filename = _safe_filename(path.name)

    docs = _load_documents(path)
    for d in docs:
        d.metadata["source"] = filename

    chunks = _split_documents(docs)
    for c in chunks:
        c.metadata["source"] = filename

    vectorstore = _get_vectorstore()

    # Remove any existing vectors for this filename to handle duplicate uploads safely.
    try:
        vectorstore._collection.delete(where={"source": filename})  # type: ignore[attr-defined]
    except Exception:
        # If collection doesn't support filtering yet, proceed without deletion.
        pass

    ids = [f"{filename}::chunk::{i}" for i in range(len(chunks))]
    vectorstore.add_documents(chunks, ids=ids)
    vectorstore.persist()

    return {"filename": filename, "chunks_indexed": len(chunks)}


def ask_question(query: str) -> Dict[str, Any]:
    """
    Retrieve top-k chunks and generate an answer. Always returns sources (filenames).
    """
    query = (query or "").strip()
    if not query:
        raise ValueError("Query must not be empty.")

    vectorstore = _get_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": FETCH_K, "lambda_mult": 0.4},
    )
    docs = retriever.invoke(query)
    docs = sorted(
        docs,
        key=lambda d: _chunk_relevance_score(query, d.page_content or ""),
        reverse=True,
    )[:MAX_CONTEXT_DOCS]

    sources = sorted(
        {str(d.metadata.get("source", "")).strip() for d in docs if d.metadata.get("source")}
    )

    context_blocks: List[str] = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        text = (d.page_content or "").strip().replace("\u0000", "")
        if len(text) > SNIPPET_CHARS:
            text = text[:SNIPPET_CHARS].rstrip() + "…"
        context_blocks.append(f"[{i}] Source: {src}\n{text}")

    context = "\n\n".join(context_blocks) if context_blocks else "No relevant context found."

    prompt = (
        "You are a policy assistant. Answer the user's question using ONLY the provided context.\n"
        "If the context does not contain the answer, reply exactly: \"I don't know based on the provided documents.\"\n"
        "Keep the answer concise and factual.\n"
        "Do not copy large chunks verbatim.\n\n"
        "Output format:\n"
        "1) Answer: <1-3 short sentences, max 80 words>\n"
        "2) Evidence:\n"
        "   - <bullet 1>\n"
        "   - <bullet 2>\n"
        "3) Sources: <comma-separated filenames>\n\n"
        f"Question:\n{query}\n\n"
        f"Context:\n{context}\n\n"
        f"Allowed sources: {', '.join(sources) if sources else 'none'}\n"
    )

    # Prefer an LLM answer, but allow an extractive fallback so the system works
    # even if a local model isn't downloaded yet.
    try:
        llm = _get_llm()
        resp = llm.invoke(prompt)
        answer_text = _trim_answer(getattr(resp, "content", str(resp)))
    except Exception:
        if not context_blocks:
            answer_text = "I don't know based on the provided documents."
        else:
            answer_text = (
                "Local LLM unavailable. Returning best matching evidence.\n\n"
                + "\n\n".join(context_blocks[:3])
            ).strip()

    # Ensure sources are always present in the API response (even if model forgot).
    return {"answer": answer_text, "sources": sources}

