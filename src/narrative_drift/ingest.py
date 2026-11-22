"""Clean articles and write them into `articles`, skipping duplicates.

An article is a duplicate when an article already kept (in this run or in the database) has the
same canonical URL, the same normalised title or the same content hash. The rules are checked in
that order and each skipped article is counted under the first rule it matches, so the earliest
article of a duplicate group wins when the input is in publication order.
"""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime
from itertools import batched
from urllib.parse import urlsplit, urlunsplit

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY

from narrative_drift.cleaning import clean_text

BATCH_SIZE = 1000

_articles = sa.table(
    "articles",
    sa.column("source", sa.Text),
    sa.column("url", sa.Text),
    sa.column("title", sa.Text),
    sa.column("title_key", sa.Text),
    sa.column("description", sa.Text),
    sa.column("published_at", sa.DateTime(timezone=True)),
    sa.column("categories", ARRAY(sa.Text)),
    sa.column("keywords", ARRAY(sa.Text)),
    sa.column("body", sa.Text),
    sa.column("clean_text", sa.Text),
    sa.column("content_hash", sa.Text),
)

_NON_WORD = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class Article:
    """An article as delivered by a source, before cleaning."""

    source: str
    url: str
    title: str
    published_at: datetime
    body: str
    description: str | None = None
    categories: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


@dataclass
class IngestReport:
    """What happened to each article passed to `ingest`."""

    received: int = 0
    empty: int = 0
    """No text left after cleaning, or a title without letters or digits."""
    duplicate_url: int = 0
    duplicate_title: int = 0
    duplicate_content: int = 0
    inserted: int = 0


def canonical_url(url: str) -> str:
    """Lower-case scheme and host, drop the fragment and a trailing slash; keep the query."""
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def title_key(title: str) -> str:
    """Normalise a title for comparison: Unicode-compatible, case-folded, punctuation removed."""
    folded = unicodedata.normalize("NFKC", title).casefold()
    return _NON_WORD.sub(" ", folded).strip()


def content_hash(text: str) -> str:
    """SHA-256 of the case-folded text with whitespace collapsed."""
    normalised = " ".join(text.casefold().split())
    return hashlib.sha256(normalised.encode()).hexdigest()


@dataclass(frozen=True)
class _Prepared:
    article: Article
    url: str
    title_key: str
    clean_text: str
    content_hash: str


@dataclass
class _SeenKeys:
    urls: set[str] = field(default_factory=set)
    title_keys: set[str] = field(default_factory=set)
    content_hashes: set[str] = field(default_factory=set)

    def add(self, url: str, title_key: str, content_hash: str) -> None:
        self.urls.add(url)
        self.title_keys.add(title_key)
        self.content_hashes.add(content_hash)


def _prepare(article: Article) -> _Prepared:
    text = clean_text(article.body)
    return _Prepared(
        article=article,
        url=canonical_url(article.url),
        title_key=title_key(article.title),
        clean_text=text,
        content_hash=content_hash(text),
    )


def _deduplicate(
    candidates: Iterable[_Prepared], seen: _SeenKeys, report: IngestReport
) -> list[_Prepared]:
    kept = []
    for candidate in candidates:
        if candidate.url in seen.urls:
            report.duplicate_url += 1
        elif candidate.title_key in seen.title_keys:
            report.duplicate_title += 1
        elif candidate.content_hash in seen.content_hashes:
            report.duplicate_content += 1
        else:
            seen.add(candidate.url, candidate.title_key, candidate.content_hash)
            kept.append(candidate)
    return kept


def _add_existing_keys(conn: sa.Connection, batch: list[_Prepared], seen: _SeenKeys) -> None:
    """Add the keys of database rows that collide with any key in `batch`."""
    query = sa.select(_articles.c.url, _articles.c.title_key, _articles.c.content_hash).where(
        sa.or_(
            _articles.c.url.in_([p.url for p in batch]),
            _articles.c.title_key.in_([p.title_key for p in batch]),
            _articles.c.content_hash.in_([p.content_hash for p in batch]),
        )
    )
    for url, key, digest in conn.execute(query):
        seen.add(url, key, digest)


def ingest(engine: sa.Engine, articles: Iterable[Article]) -> IngestReport:
    """Clean, de-duplicate and insert `articles`, one transaction per batch."""
    report = IngestReport()
    seen = _SeenKeys()
    for batch in batched(articles, BATCH_SIZE):
        report.received += len(batch)
        prepared = [_prepare(article) for article in batch]
        usable = [p for p in prepared if p.clean_text and p.title_key]
        report.empty += len(prepared) - len(usable)
        if not usable:
            continue
        with engine.begin() as conn:
            _add_existing_keys(conn, usable, seen)
            kept = _deduplicate(usable, seen, report)
            if kept:
                conn.execute(
                    sa.insert(_articles),
                    [
                        {
                            "source": p.article.source,
                            "url": p.url,
                            "title": p.article.title,
                            "title_key": p.title_key,
                            "description": p.article.description,
                            "published_at": p.article.published_at,
                            "categories": list(p.article.categories),
                            "keywords": list(p.article.keywords),
                            "body": p.article.body,
                            "clean_text": p.clean_text,
                            "content_hash": p.content_hash,
                        }
                        for p in kept
                    ],
                )
        report.inserted += len(kept)
    return report
