"""CLI demo for the Phase 3 RAG index — retrieval only, no server needed.

Usage:  python rag/ask.py "What did patch 7.39 change for Black King Bar?"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_index import load_vectorstore


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    question = " ".join(sys.argv[1:])
    retriever = load_vectorstore().as_retriever(search_kwargs={"k": 4})
    for i, doc in enumerate(retriever.invoke(question), 1):
        print(f"--- {i}. {doc.metadata.get('source', '?')} ---")
        print(doc.page_content[:600])
        print()


if __name__ == "__main__":
    main()
