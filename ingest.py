"""CLI:  python ingest.py data/pdfs [--force]"""
import argparse
import sys
from pathlib import Path

import config
from rag.ingest import ingest_pdf

ap = argparse.ArgumentParser()
ap.add_argument("path", nargs="?", default=str(config.DATA_DIR))
ap.add_argument("--force", action="store_true", help="re-ingest even if already indexed")
a = ap.parse_args()
p = Path(a.path)
files = sorted(p.glob("*.pdf")) if p.is_dir() else [p]
if not files:
    sys.exit(f"No PDFs found in {p}")
for f in files:
    last = {"stage": None}

    def cb(stage, frac, msg):
        print(f"\r  [{stage:7s}] {frac*100:5.1f}%  {msg:60s}", end="", flush=True)
    print(f"\n{f.name}")
    s = ingest_pdf(f, cb, force=a.force)
    if s.get("skipped"):
        print("  already indexed - skipped"); continue
    print(f"\n  pages={s['pages']} (ocr={s['ocr_pages']}) chunks={s['chunks']} lang={s['lang']} | "
          f"extract {s['t_extract']:.0f}s clean {s['t_clean']:.1f}s embed {s['t_embed']:.0f}s upsert {s['t_upsert']:.1f}s")
