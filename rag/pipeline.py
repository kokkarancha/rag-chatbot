"""Retrieval + rerank + generation orchestrator with per-stage timings."""
from __future__ import annotations

import time

import config
from . import embed, generate, store

NOT_FOUND = "I couldn't find this in the provided documents."


class RAG:
    def __init__(self, warmup: bool = True):
        store.ensure_collection(embed.dim())
        self._reranker = None
        if warmup:
            embed.embed_query("warmup")
            if config.RERANK:
                self.reranker.predict([("warmup", "warmup")])

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(config.RERANK_MODEL, max_length=config.RERANK_MAX_LEN,
                                          device=config.DEVICE or None)
        return self._reranker

    def retrieve(self, query, top_k=None, rerank=None, filename=None, lang=None) -> dict:
        top_k = top_k or config.TOP_K
        rerank = config.RERANK if rerank is None else rerank
        T = {}
        t = time.perf_counter(); qv = embed.embed_query(query); T["embed_ms"] = (time.perf_counter() - t) * 1e3
        t = time.perf_counter(); pts = store.search(qv, config.RETRIEVE_K, filename, lang)
        T["search_ms"] = (time.perf_counter() - t) * 1e3
        hits = [{**p.payload, "id": str(p.id), "vector_score": float(p.score), "vector_rank": r,
                 "rerank_score": None} for r, p in enumerate(pts, 1)]
        T["rerank_ms"] = 0.0
        if rerank and len(hits) > 1:
            t = time.perf_counter()
            cand = hits[:config.RERANK_CANDIDATES]
            sc = self.reranker.predict([(query, h["text"]) for h in cand], batch_size=16)
            for h, s in zip(cand, sc):
                h["rerank_score"] = float(s)
            cand.sort(key=lambda h: h["rerank_score"], reverse=True)
            hits = cand + hits[config.RERANK_CANDIDATES:]
            T["rerank_ms"] = (time.perf_counter() - t) * 1e3
        top = hits[:top_k]
        relevant = bool(top) and max(h["vector_score"] for h in top) >= config.MIN_VECTOR_SCORE
        T["retrieval_ms"] = T["embed_ms"] + T["search_ms"] + T["rerank_ms"]
        return {"hits": top, "candidates": hits, "timings": T, "relevant": relevant}

    def stream_answer(self, query, hits, relevant=True):
        if not hits or not relevant:
            yield NOT_FOUND
            return
        yield from generate.stream_chat(generate.build_messages(query, hits))

    def ask(self, query, **kw) -> dict:
        """Blocking helper for API/eval."""
        t0 = time.perf_counter()
        ret = self.retrieve(query, **kw)
        text, ttft = "", None
        for tok in self.stream_answer(query, ret["hits"], ret["relevant"]):
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1e3
            text += tok
        T = {**ret["timings"], "ttft_ms": ttft, "total_ms": (time.perf_counter() - t0) * 1e3}
        return {"query": query, "answer": text, "sources": self.sources(text, ret["hits"]),
                "hits": ret["hits"], "relevant": ret["relevant"], "timings": T}

    @staticmethod
    def sources(answer: str, hits: list[dict]) -> list[dict]:
        """Cited sources ([n]); falls back to all retrieved ones if none are cited."""
        idx = [i for i in generate.cited_indices(answer) if 1 <= i <= len(hits)]
        chosen = [(i, hits[i - 1]) for i in idx] or [(i, h) for i, h in enumerate(hits, 1)]
        return [{"ref": i, "filename": h["filename"], "pages": h["pages"], "cited": bool(idx)}
                for i, h in chosen]
