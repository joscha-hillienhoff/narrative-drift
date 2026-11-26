"""Invented test articles: rows in the TechCrunch dataset's layout, a themed article stream for
the topic model, a stream with an injected shift, and a stub encoder.

Every title, text and URL here is made up for tests.
"""

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sqlalchemy as sa

from narrative_drift.ingest import Article
from narrative_drift.topics.model import PeriodBatch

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


THEMES = {
    "bakery": ("bread", "oven", "flour", "bakery", "orbit"),
    "umbrella": ("umbrella", "rain", "forecast", "cloud", "weather"),
    "garden": ("robot", "garden", "soil", "seed", "harvest"),
}
"""Invented news themes; each article draws its nouns from one of them."""

# Articles per theme in each week from Monday 2024-01-01: the bakery theme ends after three
# weeks, the garden theme starts in the fourth.
THEME_SCHEDULE = [
    {"bakery": 15, "umbrella": 15},
    {"bakery": 15, "umbrella": 15},
    {"bakery": 15, "umbrella": 15},
    {"umbrella": 10, "garden": 20},
    {"umbrella": 10, "garden": 20},
    {"umbrella": 10, "garden": 20},
    {"garden": 25},
    {"garden": 25},
]
FIRST_WEEK = datetime(2024, 1, 1, tzinfo=UTC)


def theme_articles(schedule: list[dict[str, int]] = THEME_SCHEDULE, seed: int = 7) -> list[Article]:
    """Invented articles following `schedule`, in publication order."""
    rng = np.random.default_rng(seed)
    articles = []
    for week, counts in enumerate(schedule):
        for theme, count in counts.items():
            for _ in range(count):
                n = len(articles)
                a, b, c, d = rng.choice(THEMES[theme], 4, replace=False)
                articles.append(
                    Article(
                        source="synthetic",
                        url=f"https://news.example/{theme}/{n}",
                        title=f"Invented {theme} story {n}",
                        published_at=FIRST_WEEK
                        + timedelta(weeks=week, minutes=int(rng.integers(0, 7 * 24 * 60))),
                        body=f"The {a} and the {b} drew attention. Observers compared the {c} "
                        f"with the {d}. The market noticed. Story number {n}.",
                    )
                )
    return sorted(articles, key=lambda article: article.published_at)


class HashingEncoder:
    """Stub sentence encoder: the normalised sum of a fixed random vector per word.

    Texts that share words get similar vectors, without any model download.
    """

    def __init__(self, dimensions: int = 16) -> None:
        self.dimensions = dimensions
        self.calls: list[int] = []

    def _word(self, word: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "big")
        return np.random.default_rng(seed).normal(size=self.dimensions)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(len(texts))
        vectors = []
        for text in texts:
            words = [w.strip(".,").lower() for w in text.split()]
            vector = sum((self._word(w) for w in words if w), np.zeros(self.dimensions))
            vectors.append(vector / np.linalg.norm(vector))
        return np.array(vectors)


SHIFT_THEMES = {
    "bakery": (0, "bread oven flour bakery crust"),
    "weather": (1, "umbrella rain cloud"),
}
"""Invented themes of the shift stream: an embedding axis and the words of each article."""
SHIFT_WORDS = ("launch", "orbit", "payload", "rocket", "satellite")
"""Words the bakery theme takes up once it shifts."""
SHIFT_DIMENSIONS = 8


def shift_stream(
    periods: int, shift_at: int | None, articles_per_theme: int = 20, seed: int = 3
) -> list[PeriodBatch]:
    """Two invented themes per period; from `shift_at` on, the bakery theme moves along a new
    embedding axis and its articles use `SHIFT_WORDS`. Article IDs are `period * 1000 + n`."""
    rng = np.random.default_rng(seed)
    batches = []
    for period in range(periods):
        ids, vectors, texts = [], [], []
        for theme, (axis, words) in SHIFT_THEMES.items():
            vocabulary = words.split()
            shifted = theme == "bakery" and shift_at is not None and period >= shift_at
            for _ in range(articles_per_theme):
                vector = np.eye(SHIFT_DIMENSIONS)[axis] * 3 + rng.normal(0, 0.05, SHIFT_DIMENSIONS)
                if shifted:
                    vector += np.eye(SHIFT_DIMENSIONS)[5] * 0.3
                    vocabulary = [*SHIFT_WORDS, "bread", "oven"]
                ids.append(period * 1000 + len(ids))
                vectors.append(vector)
                texts.append(" ".join(rng.choice(vocabulary, 4)) + " news market")
        batches.append(PeriodBatch(ids, np.array(vectors), texts))
    return batches


def insert_shift_stream(
    engine: sa.Engine, model_name: str, batches: list[PeriodBatch], first_week: int = 0
) -> None:
    """Write the articles of `batches`, one week each from week `first_week` of `FIRST_WEEK`,
    straight into the database with their keyword text and their embedding from `model_name`."""
    rows, vectors = [], {}
    for week, batch in enumerate(batches, start=first_week):
        for n, (article_id, text, vector) in enumerate(
            zip(batch.article_ids, batch.keyword_texts, batch.embeddings, strict=True)
        ):
            url = f"https://news.example/shift/{article_id}"
            title = f"Invented shift story {article_id}"
            # Spread over the week, so that the last week is complete too.
            published_at = FIRST_WEEK + timedelta(weeks=week, minutes=250 * n)
            rows.append(
                {
                    "source": "synthetic",
                    "url": url,
                    "title": title,
                    "title_key": title.lower(),
                    "published_at": published_at,
                    "body": text,
                    "clean_text": text,
                    "keyword_text": text,
                    "content_hash": url,
                }
            )
            vectors[url] = vector
    articles = sa.table("articles", sa.column("id"), *(sa.column(name) for name in rows[0]))
    with engine.begin() as conn:
        conn.execute(sa.insert(articles), rows)
        ids = conn.execute(
            sa.select(articles.c.id, articles.c.url).where(articles.c.url.in_(list(vectors)))
        ).all()
        conn.execute(
            sa.text(
                "INSERT INTO article_embeddings (article_id, model_name, embedding) "
                "VALUES (:id, :model, CAST(:embedding AS vector))"
            ),
            [
                {"id": i, "model": model_name, "embedding": str(vectors[url].tolist())}
                for i, url in ids
            ],
        )
