"""Step 3 - open-source embeddings (sentence-transformers). Vectors are L2-normalised so
cosine == dot product."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import config

_model = None


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL, device=config.DEVICE or None)
        _model.max_seq_length = config.MAX_SEQ_LEN
    return _model


def dim() -> int:
    return model().get_sentence_embedding_dimension()


def count_tokens(text: str) -> int:
    return len(model().tokenizer.encode(text, add_special_tokens=False))


def embed_passages(texts, batch_size: int | None = None) -> np.ndarray:
    texts = [config.PASSAGE_PREFIX + t for t in texts]
    return model().encode(texts, batch_size=batch_size or config.EMBED_BATCH,
                          normalize_embeddings=True, show_progress_bar=False,
                          convert_to_numpy=True).astype("float32")


@lru_cache(maxsize=512)
def embed_query(q: str) -> np.ndarray:
    return model().encode(config.QUERY_PREFIX + q, normalize_embeddings=True,
                          convert_to_numpy=True).astype("float32")
