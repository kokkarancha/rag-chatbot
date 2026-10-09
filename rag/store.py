"""Step 4 - Qdrant vector DB (open source, HNSW). Server mode (Docker) gives real HNSW;
embedded QDRANT_PATH mode is brute-force and only meant for quick dev."""
from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient, models

import config


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    if config.QDRANT_PATH:
        return QdrantClient(path=config.QDRANT_PATH)
    return QdrantClient(url=config.QDRANT_URL, timeout=30)


def ensure_collection(dim: int):
    c = client()
    if c.collection_exists(config.COLLECTION):
        return
    c.create_collection(
        config.COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=config.HNSW_M, ef_construct=config.HNSW_EF_CONSTRUCT),
    )
    for f in ("pdf_id", "filename", "lang"):
        try:
            c.create_payload_index(config.COLLECTION, f, models.PayloadSchemaType.KEYWORD)
        except Exception:
            pass


def upsert(points):
    client().upsert(config.COLLECTION, points=points, wait=True)


def count() -> int:
    return client().count(config.COLLECTION, exact=True).count


def delete_pdf(pdf_id: str):
    client().delete(config.COLLECTION, points_selector=models.FilterSelector(
        filter=models.Filter(must=[models.FieldCondition(key="pdf_id", match=models.MatchValue(value=pdf_id))])))


def search(vec, k: int, filename: str | None = None, lang: str | None = None):
    must = []
    if filename:
        must.append(models.FieldCondition(key="filename", match=models.MatchValue(value=filename)))
    if lang:
        must.append(models.FieldCondition(key="lang", match=models.MatchValue(value=lang)))
    res = client().query_points(
        config.COLLECTION, query=vec.tolist(), limit=k, with_payload=True,
        query_filter=models.Filter(must=must) if must else None,
        search_params=models.SearchParams(hnsw_ef=config.HNSW_EF_SEARCH))
    return res.points
