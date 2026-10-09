"""Streamlit demo:  streamlit run app.py
Tabs: Chat (answer + citations + retrieval visualisation + latency) | Ingestion pipeline | Corpus & eval."""
import json
import time
from pathlib import Path

import fitz
import pandas as pd
import streamlit as st

import config
from rag import ingest as ing

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model, reranker and warming up…")
def get_rag():
    from rag.pipeline import RAG
    return RAG()


@st.cache_data(show_spinner=False)
def page_png(filepath: str, page: int, boxes_json: str, zoom: float = 1.2) -> bytes:
    boxes = json.loads(boxes_json)
    doc = fitz.open(filepath)
    pg = doc[page - 1]
    for b in boxes:
        if b["page"] == page:
            pg.draw_rect(fitz.Rect(b["bbox"]), color=None, fill=(1, 0.85, 0), fill_opacity=0.3)
    return pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")


def pages_str(h):
    return str(h["page_start"]) if h["page_start"] == h["page_end"] else f"{h['page_start']}–{h['page_end']}"


def render_meta(meta, key):
    T = meta["timings"]
    ok = T["total_ms"] / 1000 <= config.LATENCY_BUDGET_S
    c = st.columns(6)
    c[0].metric("Total", f"{T['total_ms']/1000:.2f}s", "within 5s" if ok else "over 5s",
                delta_color="normal" if ok else "inverse")
    c[1].metric("First token", f"{(T['ttft_ms'] or 0)/1000:.2f}s")
    c[2].metric("Embed query", f"{T['embed_ms']:.0f} ms")
    c[3].metric("ANN search", f"{T['search_ms']:.0f} ms")
    c[4].metric("Rerank", f"{T['rerank_ms']:.0f} ms")
    c[5].metric("LLM", f"{(T['total_ms']-T['retrieval_ms'])/1000:.2f}s")

    hits = meta["hits"]
    with st.expander(f"🔎 Retrieval visualisation – top {len(hits)} chunks", expanded=False):
        df = pd.DataFrame([{
            "#": i, "file": h["filename"], "pages": pages_str(h),
            "vector score": round(h["vector_score"], 4),
            "rerank score": None if h["rerank_score"] is None else round(h["rerank_score"], 3),
            "ANN rank → final": f"{h['vector_rank']} → {i}",
            "preview": h["text"][:140] + "…"} for i, h in enumerate(hits, 1)])
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.bar_chart(df.assign(label=df["#"].astype(str) + " · " + df["file"].str[:18])
                     .set_index("label")[["vector score"]])
        for i, h in enumerate(hits, 1):
            st.markdown(f"**[{i}] {h['filename']} — p. {pages_str(h)}**  "
                        f"(cosine {h['vector_score']:.3f}, {h['n_tokens']} tokens)")
            st.text(h["text"][:1200])
    with st.expander("📄 Source page previews (retrieved region highlighted)"):
        tabs = st.tabs([f"[{i}] {h['filename'][:20]} p.{h['page_start']}" for i, h in enumerate(hits, 1)])
        for t, h in zip(tabs, hits):
            with t:
                try:
                    st.image(page_png(h["filepath"], h["page_start"], json.dumps(h["boxes"])))
                except Exception as e:
                    st.caption(f"Preview unavailable: {e}")


def src_markdown(sources):
    lab = "Sources" if sources and sources[0]["cited"] else "Retrieved (no inline citation found)"
    lines = [f"- **[{s['ref']}]** `{s['filename']}` — page{'s' if len(s['pages'])>1 else ''} "
             f"{', '.join(map(str, s['pages']))}" for s in sources]
    return f"\n\n**{lab}:**\n" + "\n".join(lines)


# ------------------------------------------------------------------ sidebar
man = ing.load_manifest()
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Chunks sent to LLM (top-k)", 1, 10, config.TOP_K)
    rerank = st.toggle("Cross-encoder rerank", config.RERANK)
    scope = st.selectbox("Restrict to PDF", ["All documents"] + sorted({m["filename"] for m in man.values()}))
    st.caption(f"Embeddings: `{config.EMBED_MODEL}`  \nVector DB: Qdrant (HNSW)  \nLLM: `{config.LLM_MODEL}`")
    st.caption(f"Docs indexed: **{len(man)}** · pages: **{sum(m['pages'] for m in man.values())}** · "
               f"chunks: **{sum(m['chunks'] for m in man.values())}**")

tab_chat, tab_ing, tab_corpus = st.tabs(["💬 Chat", "📥 Ingestion pipeline", "📊 Corpus & evaluation"])

# ------------------------------------------------------------------ chat
with tab_chat:
    st.session_state.setdefault("messages", [])
    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                render_meta(m["meta"], f"h{i}")

    q = st.chat_input("Ask a question about your PDFs…")
    if q:
        if not man:
            st.warning("No PDFs ingested yet – use the Ingestion tab first.")
            st.stop()
        st.session_state.messages.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        rag = get_rag()
        with st.chat_message("assistant"):
            t0 = time.perf_counter()
            with st.spinner("Retrieving…"):
                ret = rag.retrieve(q, top_k=top_k, rerank=rerank,
                                   filename=None if scope == "All documents" else scope)
            box, text, ttft = st.empty(), "", None
            for tok in rag.stream_answer(q, ret["hits"], ret["relevant"]):
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1e3
                text += tok
                box.markdown(text + "▌")
            total = (time.perf_counter() - t0) * 1e3
            full = text + (src_markdown(rag.sources(text, ret["hits"])) if ret["relevant"] else "")
            box.markdown(full)
            meta = {"hits": ret["hits"], "timings": {**ret["timings"], "ttft_ms": ttft, "total_ms": total}}
            render_meta(meta, "new")
        st.session_state.messages.append({"role": "assistant", "content": full, "meta": meta})

# ------------------------------------------------------------------ ingestion
with tab_ing:
    st.subheader("PDF → extract/OCR → clean → chunk → embed → vector DB")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded];
      PDF -> "PyMuPDF text\\n+ Tesseract OCR" -> "Clean / dedupe\\nheaders / lang" ->
      "Chunk 500 tok\\n20% overlap" -> "Embed (bge)" -> "Qdrant HNSW" }""")
    up = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if up:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        for f in up:
            (config.DATA_DIR / f.name).write_bytes(f.getbuffer())
        st.success(f"Saved {len(up)} file(s) to {config.DATA_DIR}")
    files = sorted(config.DATA_DIR.glob("*.pdf"))
    st.write(f"{len(files)} PDF(s) in `{config.DATA_DIR}`")
    force = st.checkbox("Force re-ingest")
    if st.button("▶ Run ingestion", type="primary", disabled=not files):
        rows = []
        for f in files:
            with st.status(f"Ingesting {f.name}", expanded=True) as status:
                bar, msg = st.progress(0.0), st.empty()
                order = ["extract", "clean", "chunk", "embed"]

                def cb(stage, frac, m):
                    bar.progress((order.index(stage) + frac) / len(order))
                    msg.write(f"**{stage}** – {m}")
                s = ing.ingest_pdf(f, cb, force=force)
                status.update(label=f"{f.name}: " + ("skipped (already indexed)" if s.get("skipped") else
                              f"{s['pages']} pages, {s['chunks']} chunks"), state="complete")
            rows.append(s)
        st.dataframe(pd.DataFrame(rows).drop(columns=["filepath"], errors="ignore"), use_container_width=True)
        st.cache_resource.clear()

# ------------------------------------------------------------------ corpus / eval
with tab_corpus:
    man = ing.load_manifest()
    if man:
        df = pd.DataFrame(man.values()).drop(columns=["filepath"], errors="ignore")
        st.dataframe(df, use_container_width=True, hide_index=True)
    rp = config.ROOT / "eval" / "report.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        st.subheader("Latest evaluation")
        st.json(r)
    else:
        st.info("Run `python eval/evaluate.py` to populate evaluation metrics.")
