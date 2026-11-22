from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from synthetic import row, write_parquet

from narrative_drift.ingest import Article
from narrative_drift.sources import techcrunch


@pytest.fixture
def parquet_dir(tmp_path: Path) -> Path:
    write_parquet(tmp_path / "part-0.parquet")
    return tmp_path


def _urls(articles: list[Article]) -> list[str]:
    return [article.url for article in articles]


def test_maps_dataset_columns_onto_articles(parquet_dir: Path) -> None:
    articles, _ = techcrunch.load_articles(techcrunch.parquet_files(parquet_dir))
    umbrella = next(a for a in articles if "umbrella" in a.url)
    assert umbrella == Article(
        source="techcrunch",
        url="https://news.example/2023/07/14/umbrella-pivot/",
        title="Quantum umbrella maker pivots to rain forecasts",
        published_at=datetime(2023, 7, 14, 15, 30, tzinfo=timezone(timedelta(hours=2))),
        body="<div>An invented umbrella company now sells weather forecasts instead.</div>",
        description="An invented summary.",
        categories=("Hardware", "Climate"),
        keywords=(),
    )
    bakery = next(a for a in articles if a.title == "Orbital bakery startup raises seed round")
    assert bakery.categories == ("Startups", "Space")
    assert bakery.keywords == ("bread", "orbit")


def test_default_range_is_inclusive_and_sorted(parquet_dir: Path) -> None:
    articles, report = techcrunch.load_articles(techcrunch.parquet_files(parquet_dir))
    assert (report.rows, report.incomplete, report.in_range) == (11, 2, 7)
    assert _urls(articles)[0] == "https://news.example/2022/03/01/orbital-bakery/"
    assert _urls(articles)[-1] == "https://news.example/2026/02/15/last-day/"
    assert [a.published_at for a in articles] == sorted(a.published_at for a in articles)


def test_custom_range_and_limit(parquet_dir: Path) -> None:
    files = techcrunch.parquet_files(parquet_dir)
    articles, report = techcrunch.load_articles(files, date(2021, 12, 31), date(2022, 3, 2))
    assert report.in_range == 3
    assert _urls(articles) == [
        "https://news.example/2021/12/31/before-range/",
        "https://news.example/2022/03/01/orbital-bakery/",
        "https://NEWS.example/2022/03/01/orbital-bakery#comments",
    ]

    limited, _ = techcrunch.load_articles(files, date(2021, 12, 31), date(2026, 12, 31), limit=2)
    assert _urls(limited) == _urls(articles)[:2]


def test_reads_every_parquet_file_below_the_directory(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    write_parquet(
        tmp_path / "data" / "a.parquet", [row("https://x.example/1", "One", "2023-01-01", "A")]
    )
    write_parquet(
        tmp_path / "data" / "b.parquet", [row("https://x.example/2", "Two", "2023-01-02", "B")]
    )
    articles, _ = techcrunch.load_articles(techcrunch.parquet_files(tmp_path))
    assert _urls(articles) == ["https://x.example/1", "https://x.example/2"]


def test_missing_parquet_files_are_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        techcrunch.parquet_files(tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [("url", None), ("title", "   "), ("body_text", ""), ("published_time", "not a date")],
)
def test_incomplete_rows_are_skipped(field: str, value: str | None) -> None:
    complete = row("https://x.example/1", "Title", "2023-01-01T00:00:00Z", "Body")
    assert techcrunch.to_article(complete) is not None
    assert techcrunch.to_article({**complete, field: value}) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2024-05-06T07:08:09Z", datetime(2024, 5, 6, 7, 8, 9, tzinfo=UTC)),
        ("2024-05-06T07:08:09.5+00:00", datetime(2024, 5, 6, 7, 8, 9, 500000, tzinfo=UTC)),
        ("2024-05-06 07:08:09", datetime(2024, 5, 6, 7, 8, 9, tzinfo=UTC)),
        ("2024-05-06", datetime(2024, 5, 6, tzinfo=UTC)),
        (" 2024-05-06T09:08:09+02:00 ", datetime(2024, 5, 6, 7, 8, 9, tzinfo=UTC)),
        ("May 6, 2024", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_timestamp(value: str | None, expected: datetime | None) -> None:
    assert techcrunch.parse_timestamp(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ('["AI", "Startups"]', ("AI", "Startups")),
        ("['AI', 'Startups']", ("AI", "Startups")),
        ("AI, Startups,, ", ("AI", "Startups")),
        ("[]", ()),
        ("", ()),
        (None, ()),
    ],
)
def test_parse_list(value: str | None, expected: tuple[str, ...]) -> None:
    assert techcrunch.parse_list(value) == expected
