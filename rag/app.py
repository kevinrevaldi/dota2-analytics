"""FastAPI service for the Phase 3 Dota 2 patch & meta RAG assistant.

Endpoints:
  GET  /health  -> index status
  POST /ask     -> {"question": str, "k": int (optional, default 4)}

Behaviour: the question is matched against the Chroma index built by
build_index.py. If an LLM key is configured, the retrieved passages are
handed to the model with a grounded prompt and the answer cites its
sources; without a key the endpoint runs in retrieval-only mode and
returns the passages themselves (still fully usable for inspection).

LLM selection (first one configured wins — same pair as the thesis):
  GEMINI_API_KEY -> gemini-2.5-flash (langchain-google-genai)
  GROQ_API_KEY   -> llama-3.3-70b-versatile (langchain-groq)

Run:  uvicorn rag.app:app --port 8000   (from the repo root)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI
from pydantic import BaseModel

from build_index import STORE, load_vectorstore

app = FastAPI(title="Dota 2 Patch & Meta RAG Assistant")

_store = None


def store():
    global _store
    if _store is None:
        _store = load_vectorstore()
    return _store


class AskRequest(BaseModel):
    question: str
    k: int = 4


def get_llm():
    if os.environ.get("GEMINI_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return "gemini-2.5-flash", ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", temperature=0.2)
    if os.environ.get("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return "llama-3.3-70b-versatile", ChatGroq(
            model="llama-3.3-70b-versatile", temperature=0.2)
    return None, None


@app.get("/health")
def health() -> dict:
    exists = STORE.exists()
    count = store()._collection.count() if exists else 0
    model_name, _ = get_llm()
    return {"status": "ok", "index_built": exists, "chunks": count,
            "llm": model_name or "none (retrieval-only mode)"}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    retriever = store().as_retriever(search_kwargs={"k": req.k})
    docs = retriever.invoke(req.question)
    passages = [{"source": d.metadata.get("source", "?"),
                 "text": d.page_content} for d in docs]

    model_name, llm = get_llm()
    if llm is None:
        return {"question": req.question, "mode": "retrieval_only",
                "answer": None, "passages": passages}

    context = "\n\n".join(
        f"[{p['source']}]\n{p['text']}" for p in passages)
    prompt = (
        "You are a Dota 2 assistant. Answer the question using ONLY the "
        "context below, which comes from official-style patch notes and "
        "game data. If the context does not contain the answer, say so. "
        "Mention the patch number when the context gives one.\n\n"
        f"Context:\n{context}\n\nQuestion: {req.question}")
    answer = llm.invoke(prompt).content
    return {"question": req.question, "mode": "generated", "llm": model_name,
            "answer": answer, "passages": passages}
