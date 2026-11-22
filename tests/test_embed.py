import sys
from pathlib import Path

import numpy as np
import pytest
import sqlalchemy as sa
from synthetic import HashingEncoder, theme_articles

from narrative_drift import embed
from narrative_drift.cli import main
from narrative_drift.embed import (
    EmbeddingSetupError,
    SentenceTransformerEncoder,
    embed_articles,
    embedding_text,
    resolve_revision,
)
from narrative_drift.ingest import ingest


def test_embedding_text_joins_title_and_body() -> None:
    assert embedding_text("Invented title", "Invented body.") == "Invented title. Invented body."


def test_revision_is_pinned_for_known_models_and_required_otherwise() -> None:
    assert resolve_revision("BAAI/bge-m3", None) == embed.PINNED_REVISIONS["BAAI/bge-m3"]
    assert resolve_revision("BAAI/bge-m3", "abc123") == "abc123"
    assert resolve_revision("someone/unknown-model", "abc123") == "abc123"
    with pytest.raises(EmbeddingSetupError, match="NARRATIVE_DRIFT_EMBEDDING_REVISION"):
        resolve_revision("someone/unknown-model", None)


def test_missing_extra_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EmbeddingSetupError, match="--extra embeddings"):
        SentenceTransformerEncoder("BAAI/bge-small-en-v1.5", "abc123", 512)


def _stored(engine: sa.Engine) -> list[tuple[int, str, np.ndarray]]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.text(
                "SELECT article_id, model_name, embedding::real[] AS embedding "
                "FROM article_embeddings "
                "ORDER BY model_name, article_id"
            )
        )
        return [(row.article_id, row.model_name, np.array(row.embedding)) for row in rows]


@pytest.mark.db
def test_embeds_missing_articles_in_resumable_batches(engine: sa.Engine) -> None:
    ingest(engine, theme_articles([{"bakery": 5}]))
    encoder = HashingEncoder()

    assert list(embed_articles(engine, encoder, "stub", batch_size=2, limit=3)) == [2, 3]
    assert encoder.calls == [2, 1]
    assert len(_stored(engine)) == 3

    assert list(embed_articles(engine, encoder, "stub", batch_size=2)) == [2]
    assert list(embed_articles(engine, encoder, "stub", batch_size=2)) == []

    stored = _stored(engine)
    with engine.connect() as conn:
        articles = conn.execute(sa.text("SELECT id, title, clean_text FROM articles ORDER BY id"))
        expected = encoder.encode([embedding_text(a.title, a.clean_text) for a in articles])
    assert [row[1] for row in stored] == ["stub"] * 5
    assert np.array([row[2] for row in stored]) == pytest.approx(expected, abs=1e-6)


@pytest.mark.db
def test_each_model_keeps_its_own_embeddings(engine: sa.Engine) -> None:
    ingest(engine, theme_articles([{"bakery": 2}]))
    assert list(embed_articles(engine, HashingEncoder(4), "stub-a")) == [2]
    assert list(embed_articles(engine, HashingEncoder(8), "stub-b")) == [2]
    dimensions = {(name, len(vector)) for _, name, vector in _stored(engine)}
    assert dimensions == {("stub-a", 4), ("stub-b", 8)}


@pytest.mark.db
def test_cli_embeds_with_the_configured_model(
    engine: sa.Engine,
    test_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ingest(engine, theme_articles([{"bakery": 3}]))
    created = []

    def fake_encoder(model_name: str, revision: str, max_tokens: int) -> HashingEncoder:
        created.append((model_name, revision, max_tokens))
        return HashingEncoder()

    monkeypatch.setattr(embed, "SentenceTransformerEncoder", fake_encoder)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    monkeypatch.setenv("NARRATIVE_DRIFT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    caplog.set_level("INFO")

    assert main(["embed", "--batch-size", "2"]) == 0
    revision = embed.PINNED_REVISIONS["BAAI/bge-small-en-v1.5"]
    assert created == [("BAAI/bge-small-en-v1.5", revision, 512)]
    assert "done: 3 articles embedded with BAAI/bge-small-en-v1.5" in caplog.text
    assert {name for _, name, _ in _stored(engine)} == {"BAAI/bge-small-en-v1.5"}
