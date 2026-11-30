"""Index the Phase 3 corpus into a persistent ChromaDB store.

Pipeline (mirrors the author's undergraduate-thesis RAG architecture):
documents -> RecursiveCharacterTextSplitter chunks -> embeddings -> Chroma.

Embedding backends (env EMBEDDING_BACKEND):
  - "local" (default): Chroma's bundled ONNX all-MiniLM-L6-v2 — runs
    anywhere, no API key, used for the demo and CI.
  - "gemini": gemini-embedding-001 via langchain-google-genai — the
    embedding model used in the thesis; requires GEMINI_API_KEY.

Store: rag/chroma_db/ (collection "dota2").
Run:  python rag/build_index.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "corpus" / "docs.jsonl"
STORE = ROOT / "chroma_db"
COLLECTION = "dota2"


class LocalMiniLMEmbeddings(Embeddings):
    """LangChain wrapper over Chroma's bundled ONNX MiniLM embedder."""

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        self._fn = ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return list(map(float, self._fn([text])[0]))


def get_embeddings() -> Embeddings:
    backend = os.environ.get("EMBEDDING_BACKEND", "local")
    if backend == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        print("Embeddings: gemini-embedding-001 (thesis parity)")
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    print("Embeddings: local ONNX all-MiniLM-L6-v2 (no key needed)")
    return LocalMiniLMEmbeddings()


def load_vectorstore() -> Chroma:
    return Chroma(collection_name=COLLECTION, persist_directory=str(STORE),
                  embedding_function=get_embeddings())


def main() -> None:
    raw = [json.loads(line) for line in
           DOCS.read_text(encoding="utf-8").splitlines() if line.strip()]
    documents = [Document(page_content=d["text"],
                          metadata={"source": d["source"], "kind": d["kind"]})
                 for d in raw]
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(documents)
    print(f"{len(documents)} documents -> {len(chunks)} chunks")

    if STORE.exists():
        import shutil
        shutil.rmtree(STORE)
    store = Chroma(collection_name=COLLECTION, persist_directory=str(STORE),
                   embedding_function=get_embeddings())
    store.add_documents(chunks)
    print(f"Indexed {len(chunks)} chunks into {STORE}")


if __name__ == "__main__":
    main()
