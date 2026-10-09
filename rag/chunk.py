"""Step 2 - deterministic token-based chunking with overlap and per-chunk provenance.
Blocks (paragraphs) are the atomic unit; a chunk may span pages, and we record every
page + bounding box it touches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


@dataclass
class Unit:
    text: str
    page: int
    bbox: Optional[Tuple[float, ...]]
    n: int


def _split_long(text: str, n: int, size: int):
    words = text.split()
    step = max(1, int(len(words) * (size * 0.9) / max(n, 1)))
    return [" ".join(words[i:i + step]) for i in range(0, len(words), step)]


def make_chunks(blocks, count: Callable[[str], int], size: int = 500,
                overlap_frac: float = 0.2, min_tokens: int = 25) -> List[dict]:
    overlap = int(size * overlap_frac)
    units: List[Unit] = []
    for page, text, bbox in blocks:
        n = count(text)
        if n > size:
            for piece in _split_long(text, n, size):
                units.append(Unit(piece, page, bbox, count(piece)))
        else:
            units.append(Unit(text, page, bbox, n))

    groups, cur, cur_n, fresh = [], [], 0, False
    for u in units:
        if cur and cur_n + u.n > size:
            groups.append(cur)
            keep, k = [], 0
            for x in reversed(cur):                       # carry tail forward as overlap
                if k >= overlap:
                    break
                keep.insert(0, x); k += x.n
            while keep and sum(x.n for x in keep) + u.n > size:
                keep.pop(0)
            cur, cur_n, fresh = keep, sum(x.n for x in keep), False
        cur.append(u); cur_n += u.n; fresh = True
    if cur and fresh:
        groups.append(cur)

    chunks = []
    for g in groups:
        ntok = sum(x.n for x in g)
        if ntok < min_tokens:
            continue
        pages = sorted({x.page for x in g})
        chunks.append({
            "chunk_idx": len(chunks),
            "text": "\n".join(x.text for x in g),
            "n_tokens": ntok,
            "page_start": pages[0], "page_end": pages[-1], "pages": pages,
            "boxes": [{"page": x.page, "bbox": list(x.bbox)} for x in g if x.bbox],
        })
    return chunks
