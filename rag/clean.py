"""Step 1b - cleaning / normalisation, header+footer removal, language detection."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_DIGITS = re.compile(r"\d+")
_PAGENUM = re.compile(r"^(page\s*)?[-\u2013 ]*\d+[-\u2013 ]*(\s*(of|/)\s*\d+)?$", re.I)


def normalize_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).replace("\xad", "")   # also fixes ligatures
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)               # de-hyphenate line breaks
    t = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _key(t: str) -> str:
    return _DIGITS.sub("#", t.lower())[:120]


def _edge_idx(bl, edge):
    n = len(bl)
    if n > 2 * edge:
        return set(range(edge)) | set(range(n - edge, n))
    return {0, n - 1} if n else set()


def strip_headers_footers(pages, edge: int = 2, min_frac: float = 0.3, max_len: int = 120):
    """Normalise blocks, then drop SHORT (<= max_len chars) blocks at the top/bottom of a page
    when their digit-normalised text repeats on >= min_frac of pages (running headers/footers)
    or when they are bare page numbers. Returns (pages, n_removed)."""
    for p in pages:
        nb = [(normalize_text(t), bb) for t, bb in p["blocks"]]
        p["blocks"] = [(t, bb) for t, bb in nb if t]
    thr = max(3, int(min_frac * len(pages)))
    counts = Counter()
    for p in pages:
        bl = p["blocks"]
        for j in _edge_idx(bl, edge):
            if len(bl[j][0]) <= max_len:
                counts[_key(bl[j][0])] += 1
    removed = 0
    for p in pages:
        bl = p["blocks"]
        edges = _edge_idx(bl, edge)
        keep = []
        for j, (t, bb) in enumerate(bl):
            if j in edges and len(t) <= max_len and (counts[_key(t)] >= thr or _PAGENUM.match(t)):
                removed += 1
                continue
            keep.append((t, bb))
        p["blocks"] = keep
    return pages, removed


def detect_language(pages, sample_chars: int = 4000) -> str:
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0                      # deterministic
        mid = len(pages) // 2
        text = ""
        for p in pages[mid:] + pages[:mid]:
            text += " ".join(t for t, _ in p["blocks"]) + " "
            if len(text) >= sample_chars:
                break
        return detect(text[:sample_chars]) if text.strip() else "unknown"
    except Exception:
        return "unknown"


def flatten(pages):
    """-> list of (page_no, text, bbox)"""
    return [(p["page"], t, bb) for p in pages for t, bb in p["blocks"]]
