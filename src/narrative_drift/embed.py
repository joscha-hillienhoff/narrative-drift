"""Sentence embeddings of articles, stored in `article_embeddings` under the model's name.

The text embedded is the title followed by the cleaned body, truncated by the encoder to its
token limit. Embeddings are L2-normalised, so Euclidean and cosine distance rank alike.
"""

from collections.abc import Iterable, Sequence
from typing import Protocol

import numpy as np
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import insert

DEFAULT_MODEL = "BAAI/bge-m3"
PINNED_REVISIONS = {
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
}
"""Hugging Face commit used for each known model unless a revision is configured."""

BATCH_SIZE = 64

_articles = sa.table(
    "articles",
    sa.column("id", sa.BigInteger),
    sa.column("title", sa.Text),
    sa.column("clean_text", sa.Text),
)
_embeddings = sa.table(
    "article_embeddings",
    sa.column("article_id", sa.BigInteger),
    sa.column("model_name", sa.Text),
    sa.column("embedding", Vector()),
)


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One L2-normalised row per text."""
        ...


class EmbeddingSetupError(RuntimeError):
    """The encoder cannot be created: a missing extra or an unpinned model."""


class SentenceTransformerEncoder:
    """A sentence-transformers model at a pinned revision."""

    def __init__(self, model_name: str, revision: str, max_tokens: int) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise EmbeddingSetupError(
                "the embedding step needs the `embeddings` extra: uv sync --extra embeddings"
            ) from error
        self._model = SentenceTransformer(model_name, revision=revision)
        self._model.max_seq_length = max_tokens

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )


def resolve_revision(model_name: str, revision: str | None) -> str:
    """The configured revision, else the pinned one; unpinned models need an explicit revision."""
    if revision:
        return revision
    if model_name in PINNED_REVISIONS:
        return PINNED_REVISIONS[model_name]
    raise EmbeddingSetupError(
        f"no pinned revision for {model_name}; set NARRATIVE_DRIFT_EMBEDDING_REVISION to a commit"
    )


def embedding_text(title: str, clean_text: str) -> str:
    return f"{title}. {clean_text}"


def _pending(conn: sa.Connection, model_name: str, after_id: int, limit: int) -> list[sa.Row]:
    embedded = sa.exists().where(
        _embeddings.c.article_id == _articles.c.id, _embeddings.c.model_name == model_name
    )
    query = (
        sa.select(_articles.c.id, _articles.c.title, _articles.c.clean_text)
        .where(_articles.c.clean_text.is_not(None), _articles.c.id > after_id, ~embedded)
        .order_by(_articles.c.id)
        .limit(limit)
    )
    return list(conn.execute(query))


def embed_articles(
    engine: sa.Engine,
    encoder: Encoder,
    model_name: str,
    batch_size: int = BATCH_SIZE,
    limit: int | None = None,
) -> Iterable[int]:
    """Embed cleaned articles that have no embedding for `model_name`; yields the running count.

    Each batch is committed on its own, so an interrupted run resumes where it stopped.
    """
    done = 0
    last_id = 0
    while limit is None or done < limit:
        size = batch_size if limit is None else min(batch_size, limit - done)
        with engine.connect() as conn:
            rows = _pending(conn, model_name, last_id, size)
        if not rows:
            return
        vectors = encoder.encode([embedding_text(row.title, row.clean_text) for row in rows])
        with engine.begin() as conn:
            # A concurrent run may have embedded some of these articles meanwhile.
            conn.execute(
                insert(_embeddings).on_conflict_do_nothing(),
                [
                    {"article_id": row.id, "model_name": model_name, "embedding": vector}
                    for row, vector in zip(rows, vectors, strict=True)
                ],
            )
        done += len(rows)
        last_id = rows[-1].id
        yield done
