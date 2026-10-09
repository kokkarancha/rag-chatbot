"""Step 1a - text extraction. Native text via PyMuPDF, OCR (Tesseract) for scanned pages
and for large embedded images. Pages are processed in parallel across processes."""
from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor

import fitz  # PyMuPDF

import config


def _ocr(pix, lang: str) -> str:
    import pytesseract
    from PIL import Image
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return pytesseract.image_to_string(img, lang=lang)


def _paragraphs(text: str):
    return [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _extract_range(job):
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # avoid CPU oversubscription with N workers
    path, start, end, cfg = job
    doc = fitz.open(path)
    out = []
    for i in range(start, end):
        page = doc[i]
        area = page.rect.width * page.rect.height
        blocks = []
        for b in page.get_text("blocks", sort=True):          # (x0,y0,x1,y1,text,no,type)
            if b[6] == 0 and b[4].strip():
                blocks.append((b[4], tuple(round(v, 1) for v in b[:4])))
        chars = sum(len(t.strip()) for t, _ in blocks)
        method = "native"
        if chars < cfg["min_chars"]:
            if cfg["ocr"]:                                    # scanned page -> full-page OCR
                pix = page.get_pixmap(dpi=cfg["dpi"], colorspace=fitz.csRGB)
                blocks = [(p, None) for p in _paragraphs(_ocr(pix, cfg["lang"]))]
                method = "ocr"
        elif cfg["ocr"] and cfg["ocr_images"]:                # native page + big embedded images
            for info in page.get_image_info():
                r = fitz.Rect(info["bbox"]) & page.rect
                if r.is_empty or r.width * r.height < cfg["img_frac"] * area:
                    continue
                pix = page.get_pixmap(dpi=cfg["dpi"], clip=r, colorspace=fitz.csRGB)
                txt = _ocr(pix, cfg["lang"])
                if len(txt.strip()) >= cfg["min_chars"]:      # skip pure photos
                    blocks.append((" ".join(_paragraphs(txt)), tuple(round(v, 1) for v in r)))
                    method = "native+ocr"
        out.append({"page": i + 1, "method": method, "blocks": blocks})
    return out


def extract_pdf(path, workers: int | None = None, progress=None, step: int = 8):
    """Return list of {'page', 'method', 'blocks': [(text, bbox|None)]} in page order."""
    workers = workers or config.WORKERS
    with fitz.open(path) as d:
        n = d.page_count
    cfg = dict(min_chars=config.MIN_NATIVE_CHARS, ocr=config.OCR_ENABLED, lang=config.OCR_LANG,
               dpi=config.OCR_DPI, ocr_images=config.OCR_EMBEDDED_IMAGES,
               img_frac=config.OCR_IMAGE_MIN_FRAC)
    jobs = [(str(path), s, min(s + step, n), cfg) for s in range(0, n, step)]
    pages, done = [], 0
    if workers <= 1:
        results = map(_extract_range, jobs)
        for r in results:
            pages += r; done += len(r)
            progress and progress(done, n)
    else:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_extract_range, jobs):
                pages += r; done += len(r)
                progress and progress(done, n)
    return sorted(pages, key=lambda p: p["page"])
