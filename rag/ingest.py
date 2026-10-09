"""Ingestion pipeline: PDF -> extract/OCR -> clean -> chunk -> embed -> Qdrant.
Idempotent: pdf_id = sha1(file)[:12]; point ids = uuid5(pdf_id:chunk_idx), so re-running
produces the same vectors/ids (reproducible)."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

from qdrant_client import models

import config
from . import chunk, clean, embed, extract, store


def pdf_id_of(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def load_manifest() -> dict:
    if config.MANIFEST_PATH.exists():
        return json.loads(config.MANIFEST_PATH.read_text())
    return {}


def _save_manifest(m):
    config.MANIFEST_PATH.write_text(json.dumps(m, indent=2))


def ingest_pdf(path, progress=None, force: bool = False) -> dict:
    """progress(stage:str, fraction:float, message:str)"""
    path = Path(path).resolve()
    pid = pdf_id_of(path)
    man = load_manifest()
    if pid in man and not force:
        return {**man[pid], "skipped": True}
    emit = progress or (lambda *a: None)
    store.ensure_collection(embed.dim())
    if pid in man:
        store.delete_pdf(pid)

    t = time.perf_counter(); st = {}
    pages = extract.extract_pdf(path, progress=lambda d, n: emit("extract", d / n, f"{d}/{n} pages"))
    st["t_extract"] = time.perf_counter() - t

    t = time.perf_counter(); emit("clean", 0, "removing headers/footers, detecting language")
    pages, removed = clean.strip_headers_footers(pages)
    lang = clean.detect_language(pages)
    st["t_clean"] = time.perf_counter() - t
    emit("clean", 1, f"lang={lang}, removed {removed} header/footer blocks")

    t = time.perf_counter(); emit("chunk", 0, "chunking")
    chunks = chunk.make_chunks(clean.flatten(pages), embed.count_tokens,
                               config.CHUNK_TOKENS, config.CHUNK_OVERLAP, config.MIN_CHUNK_TOKENS)
    st["t_chunk"] = time.perf_counter() - t; emit("chunk", 1, f"{len(chunks)} chunks")

    t_embed = t_up = 0.0
    B = 256
    for s in range(0, len(chunks), B):
        batch = chunks[s:s + B]
        t = time.perf_counter()
        vecs = embed.embed_passages([c["text"] for c in batch])
        t_embed += time.perf_counter() - t
        pts = [models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{pid}:{c['chunk_idx']}")),
            vector=v.tolist(),
            payload={**c, "pdf_id": pid, "filename": path.name, "filepath": str(path), "lang": lang})
            for c, v in zip(batch, vecs)]
        t = time.perf_counter(); store.upsert(pts); t_up += time.perf_counter() - t
        done = min(s + B, len(chunks))
        emit("embed", done / len(chunks), f"{done}/{len(chunks)} chunks embedded + indexed")
    st["t_embed"], st["t_upsert"] = t_embed, t_up

    meths = [p["method"] for p in pages]
    st.update(pdf_id=pid, filename=path.name, filepath=str(path), pages=len(pages),
              native_pages=meths.count("native"), ocr_pages=sum("ocr" in m for m in meths),
              removed_hf_blocks=removed, chunks=len(chunks), lang=lang,
              avg_chunk_tokens=round(sum(c["n_tokens"] for c in chunks) / max(len(chunks), 1)))
    man[pid] = st; _save_manifest(man)
    return st
