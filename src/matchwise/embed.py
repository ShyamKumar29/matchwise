from functools import lru_cache

import numpy as np

from . import config


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding  # slow import; only load when needed

    return TextEmbedding(config.EMBED_MODEL, cache_dir=config.EMBED_CACHE_DIR)


def warm() -> None:
    """Download the model ahead of time (used in the Docker build)."""
    _model()


def passages(texts: list[str]) -> list[np.ndarray]:
    return list(_model().passage_embed(texts))


def query(text: str) -> np.ndarray:
    return next(iter(_model().query_embed([text])))
