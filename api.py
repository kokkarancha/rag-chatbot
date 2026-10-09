"""REST API:  uvicorn api:app --port 8000   ->  POST /ask {"question": "..."}"""
from fastapi import FastAPI
from pydantic import BaseModel

from rag.pipeline import RAG

app = FastAPI(title="PDF RAG API")
rag = RAG()


class Q(BaseModel):
    question: str
    top_k: int = 5
    rerank: bool = True
    filename: str | None = None


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(q: Q):
    r = rag.ask(q.question, top_k=q.top_k, rerank=q.rerank, filename=q.filename)
    return {"answer": r["answer"], "sources": r["sources"], "timings_ms": r["timings"],
            "retrieved": [{"filename": h["filename"], "pages": h["pages"], "vector_score": h["vector_score"],
                           "rerank_score": h["rerank_score"], "text": h["text"][:500]} for h in r["hits"]]}
