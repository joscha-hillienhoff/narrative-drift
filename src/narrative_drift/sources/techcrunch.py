"""Loader for the TechCrunch articles dataset on Hugging Face.

The dataset is gated: each user requests access on its dataset page and authenticates with their
own Hugging Face account (`hf auth login` or `HF_TOKEN`). The files are downloaded into the local
Hugging Face cache at the pinned revision and read from there; nothing is redistributed.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from narrative_drift.ingest import Article

DATASET_ID = "EhsanShahbazi/techcrunch-articles"
SOURCE = "techcrunch"
DEFAULT_SINCE = date(2022, 1, 1)
DEFAULT_UNTIL = date(2026, 2, 15)
COLUMNS = ["url", "title", "description", "published_time", "categories", "keywords", "body_text"]


@dataclass
class LoadReport:
    rows: int = 0
    incomplete: int = 0
    """Rows without a URL, title, body or parseable publication time."""
    in_range: int = 0
    """Complete rows published inside the requested date range."""


def download(revision: str) -> Path:
    """Download the dataset's Parquet files at `revision` and return their directory."""
    snapshot = snapshot_download(
        DATASET_ID, repo_type="dataset", revision=revision, allow_patterns="data/*.parquet"
    )
    return Path(snapshot) / "data"


def parquet_files(directory: Path) -> list[Path]:
    files = sorted(directory.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet files in {directory}")
    return files


def load_articles(
    files: Iterable[Path],
    since: date = DEFAULT_SINCE,
    until: date = DEFAULT_UNTIL,
    limit: int | None = None,
) -> tuple[list[Article], LoadReport]:
    """Read the articles published from `since` to `until` (both inclusive, UTC days).

    The result is sorted by publication time and URL. `limit` keeps only the earliest articles.
    """
    start = datetime.combine(since, time(), UTC)
    end = datetime.combine(until + timedelta(days=1), time(), UTC)
    report = LoadReport()
    articles = []
    for row in _rows(files):
        report.rows += 1
        article = to_article(row)
        if article is None:
            report.incomplete += 1
        elif start <= article.published_at < end:
            articles.append(article)
    report.in_range = len(articles)
    articles.sort(key=lambda article: (article.published_at, article.url))
    return articles[:limit], report


def to_article(row: dict[str, Any]) -> Article | None:
    """Map one dataset row onto an `Article`, or None when a required field is missing."""
    url = _text(row["url"])
    title = _text(row["title"])
    body = _text(row["body_text"])
    published_at = parse_timestamp(row["published_time"])
    if not (url and title and body and published_at):
        return None
    return Article(
        source=SOURCE,
        url=url,
        title=title,
        published_at=published_at,
        body=body,
        description=_text(row["description"]),
        categories=parse_list(row["categories"]),
        keywords=parse_list(row["keywords"]),
    )


def parse_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp; one without a time zone is taken as UTC."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def parse_list(value: str | None) -> tuple[str, ...]:
    """Parse a JSON array of strings or a comma-separated string into a tuple of names."""
    if not value or not value.strip():
        return ()
    stripped = value.strip()
    items: list[Any]
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
        except json.JSONDecodeError:
            items = stripped.strip("[]").split(",")
    else:
        items = stripped.split(",")
    return tuple(name for item in items if (name := str(item).strip().strip("'\"").strip()))


def _text(value: str | None) -> str | None:
    return (value.strip() or None) if value else None


def _rows(files: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=COLUMNS, batch_size=2048):
            yield from batch.to_pylist()
