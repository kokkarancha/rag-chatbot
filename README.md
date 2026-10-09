# Open-source RAG Chatbot over large PDFs

PDF (native + scanned) → extract/OCR → clean → chunk → embed → **Qdrant (HNSW)** → rerank → LLM answer with **PDF name + page citations**.
100 % free/open-source stack, streaming UI, per-stage latency, retrieval visualisation, evaluation harness.

```
 PDFs ──► PyMuPDF text ─┐
          Tesseract OCR ┴► clean (NFKC, de-hyphenate, header/footer removal, langdetect)
                         ► chunk (500 tok, 20 % overlap, page+bbox metadata)
                         ► BAAI/bge-small-en-v1.5 embeddings ─► Qdrant (HNSW, cosine)

 question ► embed ► ANN top-20 ► cross-encoder rerank (top-12 → top-5) ► LLM (streamed) ► answer + [n] citations
```

| Requirement | Where |
|---|---|
| Native extraction + OCR (scanned pages **and** large embedded images) | `rag/extract.py` |
| Clean / normalise / header-footer removal / language | `rag/clean.py` |
| 500-token chunks, 20 % overlap, metadata (pdf id, filename, pages, bbox) | `rag/chunk.py` |
| Open-source embeddings, persisted | `rag/embed.py`, Qdrant volume |
| HNSW ANN index + top-K with scores | `rag/store.py` |
| Cross-encoder reranker (toggle) | `rag/pipeline.py` |
| LLM answer + provenance + safety prompt | `rag/generate.py` |
| Chat UI, ingestion demo, retrieval viz, latency, page preview with highlighted bbox | `app.py` |
| REST API | `api.py` |
| R@k, MRR, p95 latency, citation accuracy, hallucination rate | `eval/` |
| Reproducibility | deterministic chunking, `uuid5` point ids, sha1 pdf ids, idempotent re-ingest |

## 1. Setup

```bash
# system: Tesseract OCR (add language packs you need, e.g. tesseract-ocr-hin)
sudo apt install tesseract-ocr          # macOS: brew install tesseract
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

docker compose up -d                    # Qdrant on :6333  (real HNSW)
```

**LLM (pick one, both free):**
- *Local:* install [Ollama](https://ollama.com), then `ollama pull llama3.2:3b` (use a GPU or Apple Silicon for speed).
- *Hosted free tier (recommended on CPU-only laptops):* a Groq key – set `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` in `.env` (check Groq's current model names).

## 2. Get ≥10 PDFs of ≥200 pages
Use public, freely redistributable documents: OpenStax textbooks, IPCC / WHO / World Bank / RBI / government reports,
long arXiv surveys, RFC/standards collections, Python/Postgres/Linux manuals as PDF. Put them in `data/pdfs/`.
To test OCR, make scanned copies:
`python scripts/make_scanned_pdf.py data/pdfs/book.pdf data/pdfs/book_scanned.pdf --pages 220`

## 3. Ingest, then chat
```bash
python ingest.py data/pdfs          # CLI with progress; re-runs skip already-indexed files (--force to redo)
streamlit run app.py                # demo UI  (Ingestion tab does the same thing visually)
uvicorn api:app --port 8000         # optional API: POST /ask {"question": "..."}
```
Rough ingestion time for 10 × 200 pages on an 8-core CPU: ~10–25 min (OCR of scanned pages dominates; each page ≈ 1–3 s of Tesseract, parallelised over `WORKERS`).

## 4. Evaluate
```bash
python eval/synth_qa.py --n 60                    # auto-generates Q/A with gold (file, pages); spot-check by hand
python eval/evaluate.py --judge                   # R@1/3/5/10, MRR, p50/p95 latency, citation accuracy, hallucination rate
python eval/evaluate.py --no-generate             # retrieval-only (isolates ANN + rerank speed/quality)
```
Metrics: **Recall@k / MRR** = gold (filename, page) appears in top-k (page-level match). **Citation accuracy** = answer's `[n]` are valid and at least one points to a gold chunk.
**Hallucination rate** = share of answers an LLM judge marks as not supported by the retrieved context (use a stronger judge model than the generator if you can; spot-check manually).

## 5. Hitting the 2–5 s target
Budget: embed ≈ 20–60 ms · ANN ≈ 5–30 ms · rerank ≈ 150–700 ms (CPU) · LLM first token ≈ 0.3–1.5 s + ~150 tokens generation.
The LLM dominates, so:

| Lever | Setting |
|---|---|
| Fast LLM | Groq free tier, or a GPU/Apple-Silicon local model (3–8B, quantised) – CPU-only 3B ≈ 8–15 tok/s will *not* finish 150 tokens in 5 s (but first token still streams in ~1 s) |
| Shorter answers | `LLM_MAX_TOKENS=250`, prompt asks for ≤150 words |
| Less context | `TOP_K=4`, `CHUNK_TOKENS=400` |
| Cheaper rerank | `RERANK_CANDIDATES=8`, `RERANK_MAX_LEN=256`, or `RERANK=0` |
| ANN | `HNSW_EF_SEARCH=64` (lower = faster, slightly less recall) |
| Warm models | app warms embedder/reranker on start; keep Ollama loaded (`OLLAMA_KEEP_ALIVE=24h`) |
| Query cache | query embeddings are LRU-cached |

Report **both** time-to-first-token and full-answer p95 in your write-up; the UI and `evaluate.py` show both.

## 6. Demo script (5 min)
1. Ingestion tab: show the pipeline diagram, run ingestion on a PDF → live stage progress, pages native vs OCR, chunks, timings; Corpus tab shows ≥10 docs / ≥2000 pages.
2. Chat: ask a factual question → streamed answer with `[1][2]` + *Sources: file – pages*; point at the latency badge (≤5 s).
3. Open **Retrieval visualisation**: ANN rank → reranked order, scores, chunk text; open **Source page previews** to show the highlighted region on the real PDF page.
4. Ask something not in the corpus → "I couldn't find this in the provided documents." (hallucination guard).
5. Ask about a scanned PDF to show OCR-based retrieval.
6. Show `eval/report.json` numbers.

## 7. Known limits / next steps
- bge-small is English; for multilingual corpora use `intfloat/multilingual-e5-base` (set prefixes `query: `/`passage: `) or `BAAI/bge-m3` and the matching `OCR_LANG` (e.g. `eng+hin`).
- Tables/figures are only searchable via OCR/text; add a layout/table extractor (e.g. `pymupdf4llm`) if tables matter.
- Add hybrid BM25 (Qdrant sparse vectors) for exact-term queries, and chat-history query rewriting for follow-ups.
- Embedded-mode Qdrant (`QDRANT_PATH`) is brute-force; use the Docker server for true HNSW.
