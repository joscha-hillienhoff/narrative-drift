from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import sqlalchemy as sa
from huggingface_hub.errors import GatedRepoError
from synthetic import write_parquet

from narrative_drift import db
from narrative_drift.cleaning import clean_text
from narrative_drift.cli import main
from narrative_drift.ingest import (
    Article,
    IngestReport,
    canonical_url,
    content_hash,
    ingest,
    title_key,
)
from narrative_drift.sources import techcrunch

BASE = Article(
    source="synthetic",
    url="https://news.example/2024/01/02/invented-launch/",
    title="Invented company launches imaginary product",
    published_at=datetime(2024, 1, 2, 9, tzinfo=UTC),
    body="<p>An invented company launched an imaginary product today.</p>",
    description="An invented summary.",
    categories=("Startups",),
    keywords=("launch", "product"),
)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://news.example/a/b/", "https://news.example/a/b"),
        (" HTTPS://News.Example/a/B#section ", "https://news.example/a/B"),
        ("https://news.example/a?id=1", "https://news.example/a?id=1"),
        ("https://news.example/", "https://news.example"),
    ],
)
def test_canonical_url(url: str, expected: str) -> None:
    assert canonical_url(url) == expected


def test_title_key_ignores_case_punctuation_and_spacing() -> None:
    assert title_key("Invented Co. raises $5M -- again!") == "invented co raises 5m again"
    assert title_key("\uff37\uff29\uff24\uff25   letters") == title_key("wide letters")
    assert title_key("?!") == ""


def test_content_hash_ignores_case_and_whitespace() -> None:
    assert content_hash("Some  invented\ntext") == content_hash("some invented text")
    assert content_hash("Some invented text") != content_hash("Other invented text")


@pytest.fixture
def engine(test_database_url: str) -> Iterator[sa.Engine]:
    db.downgrade(test_database_url, "base")
    db.upgrade(test_database_url)
    engine = sa.create_engine(test_database_url)
    yield engine
    engine.dispose()
    db.downgrade(test_database_url, "base")


def _count(engine: sa.Engine) -> int:
    with engine.connect() as conn:
        return conn.execute(sa.text("SELECT count(*) FROM articles")).scalar_one()


@pytest.mark.db
def test_stores_cleaned_article_with_its_keys(engine: sa.Engine) -> None:
    assert ingest(engine, [BASE]) == IngestReport(received=1, inserted=1)
    with engine.connect() as conn:
        stored = conn.execute(sa.text("SELECT * FROM articles")).mappings().one()
    assert stored["source"] == "synthetic"
    assert stored["url"] == "https://news.example/2024/01/02/invented-launch"
    assert stored["title"] == BASE.title
    assert stored["title_key"] == title_key(BASE.title)
    assert stored["description"] == BASE.description
    assert stored["published_at"] == BASE.published_at
    assert stored["categories"] == ["Startups"]
    assert stored["keywords"] == ["launch", "product"]
    assert stored["body"] == BASE.body
    assert stored["clean_text"] == "An invented company launched an imaginary product today."
    assert stored["content_hash"] == content_hash(clean_text(BASE.body))


@pytest.mark.db
@pytest.mark.parametrize(
    ("duplicate", "counter"),
    [
        (
            replace(BASE, url="https://NEWS.example/2024/01/02/invented-launch#top", title="New"),
            "duplicate_url",
        ),
        (
            replace(
                BASE,
                url="https://other.example/1",
                title="INVENTED company launches: imaginary product!",
                body="A completely different invented text.",
            ),
            "duplicate_title",
        ),
        (
            replace(
                BASE,
                url="https://other.example/2",
                title="Mirror headline",
                body="An invented company   launched an imaginary product today.",
            ),
            "duplicate_content",
        ),
    ],
)
def test_each_dedup_rule_within_a_run_and_against_the_database(
    engine: sa.Engine, duplicate: Article, counter: str
) -> None:
    expected = IngestReport(received=2, inserted=1, **{counter: 1})
    assert ingest(engine, [BASE, duplicate]) == expected

    rerun = ingest(engine, [duplicate])
    assert rerun == IngestReport(received=1, **{counter: 1})
    assert _count(engine) == 1


@pytest.mark.db
def test_the_first_matching_rule_counts(engine: sa.Engine) -> None:
    report = ingest(engine, [BASE, replace(BASE, title="Changed title")])
    assert report == IngestReport(received=2, inserted=1, duplicate_url=1)


@pytest.mark.db
def test_empty_articles_are_skipped(engine: sa.Engine) -> None:
    script_only = replace(BASE, body="<script>renderWidget();</script>")
    no_title_words = replace(BASE, url="https://other.example/3", title="!!!")
    assert ingest(engine, [script_only, no_title_words]) == IngestReport(received=2, empty=2)
    assert _count(engine) == 0


@pytest.mark.db
def test_spans_batches(engine: sa.Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("narrative_drift.ingest.BATCH_SIZE", 2)
    articles = [
        replace(
            BASE, url=f"https://news.example/{i}", title=f"Invented story {i}", body=f"Text {i}"
        )
        for i in range(5)
    ]
    report = ingest(engine, [*articles, replace(articles[0], url="https://other.example/x")])
    assert report == IngestReport(received=6, inserted=5, duplicate_title=1)


@pytest.mark.db
def test_cli_round_trip(
    engine: sa.Engine,
    test_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    write_parquet(data_dir / "part-0.parquet")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    caplog.set_level("INFO")

    assert main(["ingest", "techcrunch", "--data-dir", str(data_dir)]) == 0
    assert "read 11 rows: 2 incomplete, 7 published 2022-01-01 to 2026-02-15" in caplog.text
    assert "(1 by URL, 1 by title, 1 by content) and 1 empty" in caplog.text
    assert "inserted 3 articles" in caplog.text
    with engine.connect() as conn:
        urls = conn.execute(sa.text("SELECT url FROM articles ORDER BY published_at")).scalars()
        assert list(urls) == [
            "https://news.example/2022/03/01/orbital-bakery",
            "https://news.example/2023/07/14/umbrella-pivot",
            "https://news.example/2026/02/15/last-day",
        ]

    caplog.clear()
    assert main(["ingest", "techcrunch", "--data-dir", str(data_dir), "--limit", "2"]) == 0
    assert "inserted 0 articles" in caplog.text
    assert _count(engine) == 3


def test_cli_rejects_an_inverted_range(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", "postgresql://unused")
    with pytest.raises(SystemExit) as exit_info:
        main(["ingest", "techcrunch", "--since", "2024-02-01", "--until", "2024-01-01"])
    assert exit_info.value.code == 2
    assert "--since must not be after --until" in capsys.readouterr().err


def test_cli_explains_missing_dataset_access(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def gated(revision: str) -> Path:
        raise GatedRepoError("restricted", response=MagicMock())

    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", "postgresql://unused")
    monkeypatch.setattr(techcrunch, "download", gated)
    with pytest.raises(SystemExit) as exit_info:
        main(["ingest", "techcrunch"])
    assert exit_info.value.code == 1
    assert "hf auth login" in capsys.readouterr().err
