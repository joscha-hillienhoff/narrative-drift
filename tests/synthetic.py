"""Invented articles in the column layout of the TechCrunch dataset, written to Parquet on demand.

Every title, text and URL here is made up for tests.
"""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATASET_COLUMNS = [
    "url",
    "title",
    "description",
    "author",
    "published_time",
    "modified_time",
    "og_image",
    "categories",
    "keywords",
    "body_text",
    "scraped_at_utc",
]

BAKERY_BODY = (
    "<p>Orbital Crumbs, a fictional bakery, says it will bake bread in low orbit.</p>\n"
    "<p>The company raised a seed round from invented investors.</p>"
)


def row(
    url: str,
    title: str,
    published_time: str | None,
    body_text: str | None,
    *,
    description: str | None = "An invented summary.",
    categories: str | None = '["Startups", "Space"]',
    keywords: str | None = "bread, orbit",
) -> dict[str, str | None]:
    return {
        "url": url,
        "title": title,
        "description": description,
        "author": "Synthetic Author",
        "published_time": published_time,
        "modified_time": published_time,
        "og_image": None,
        "categories": categories,
        "keywords": keywords,
        "body_text": body_text,
        "scraped_at_utc": "2026-02-20T00:00:00Z",
    }


# In file order, which is deliberately not publication order.
ROWS = [
    row(
        "https://news.example/2023/07/14/umbrella-pivot/",
        "Quantum umbrella maker pivots to rain forecasts",
        "2023-07-14T15:30:00+02:00",
        "<div>An invented umbrella company now sells weather forecasts instead.</div>",
        categories="Hardware, Climate",
        keywords=None,
    ),
    row(
        "https://news.example/2022/03/01/orbital-bakery/",
        "Orbital bakery startup raises seed round",
        "2022-03-01T09:00:00Z",
        BAKERY_BODY,
    ),
    # Same URL as the bakery article once canonicalised.
    row(
        "https://NEWS.example/2022/03/01/orbital-bakery#comments",
        "Orbital bakery follow-up",
        "2022-03-02T09:00:00Z",
        "A different invented text about the same page.",
    ),
    # Same title as the bakery article once normalised.
    row(
        "https://news.example/2022/03/05/orbital-bakery-again/",
        "Orbital Bakery Startup Raises Seed Round!",
        "2022-03-05T09:00:00Z",
        "Another invented text under a repeated headline.",
    ),
    # Same text as the bakery article once cleaned.
    row(
        "https://mirror.example/orbital-bakery-copy",
        "Mirror site copies bakery story",
        "2022-03-03T09:00:00Z",
        "  Orbital Crumbs, a fictional bakery, says it will bake bread in low orbit. "
        "The company raised a seed round from invented investors.  ",
    ),
    row(
        "https://news.example/2021/12/31/before-range/",
        "Invented story from before the default range",
        "2021-12-31T23:59:59Z",
        "This invented article is published one second too early.",
    ),
    row(
        "https://news.example/2026/02/15/last-day/",
        "Invented story on the last day of the range",
        "2026-02-15T23:59:59Z",
        "This invented article is published on the last included day.",
    ),
    row(
        "https://news.example/2026/02/16/after-range/",
        "Invented story from after the default range",
        "2026-02-16T00:00:00Z",
        "This invented article is published one second too late.",
    ),
    row(
        "https://news.example/2024/01/01/no-body/",
        "Invented story without a body",
        "2024-01-01T08:00:00Z",
        None,
    ),
    row(
        "https://news.example/2024/02/01/bad-date/",
        "Invented story with an unreadable date",
        "sometime last week",
        "This invented article has a publication time that cannot be parsed.",
    ),
    row(
        "https://news.example/2024/03/01/only-script/",
        "Invented story whose body is only a script",
        "2024-03-01T08:00:00Z",
        "<script>renderWidget();</script>",
    ),
]


def write_parquet(path: Path, rows: list[dict[str, str | None]] = ROWS) -> Path:
    """Write `rows` with every column as `large_string`, as in the published dataset."""
    schema = pa.schema([(name, pa.large_string()) for name in DATASET_COLUMNS])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return path
