"""The self-contained demo: every pipeline step on a small committed corpus, offline.

The corpus (`demo/corpus.parquet`) holds invented articles with injected shifts and their
embeddings, computed once with the model named in the file's metadata, so no model is loaded
and nothing is downloaded. The example user topics in `demo/user_topics.yaml` are added when
missing and matched against the run. Labels, the interpretations of the detected and the user
topics' shifts and the daily briefings of two weeks come from the replies recorded for this
corpus in `demo/llm-replay` through the `replay` provider, at no cost. Every step processes only
what is missing, so the demo can be re-run on the same database; the user topics are recomputed
each time, so their interpretations are requested again, from the same recorded replies.
"""

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sqlalchemy as sa
import yaml
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import insert

from narrative_drift import keywords
from narrative_drift.ingest import Article, canonical_url, ingest
from narrative_drift.llm.briefing import run_briefings
from narrative_drift.llm.interpret import run_interpretations, run_user_interpretations
from narrative_drift.llm.labels import run_labels
from narrative_drift.llm.providers import ReplayProvider
from narrative_drift.signals.detect import SIGNAL_TYPES, SignalConfig
from narrative_drift.signals.run import run_signals
from narrative_drift.topics.model import TopicModelConfig
from narrative_drift.topics.periods import Period
from narrative_drift.topics.run import run_topics
from narrative_drift.user_topics import store as user_topic_store
from narrative_drift.user_topics.matching import normalize_keywords
from narrative_drift.user_topics.run import SIGNAL_TYPES as USER_SIGNAL_TYPES
from narrative_drift.user_topics.run import UserTopicConfig, run_user_topics

logger = logging.getLogger(__name__)

FIXTURE_DIR = Path("demo")
CORPUS_FILE = "corpus.parquet"
REPLAY_DIR = "llm-replay"
USER_TOPICS_FILE = "user_topics.yaml"
REPLAY_MODEL = "demo-fixture"
"""Model name of the recorded replies: they were written once for this corpus, not by a model
the demo runs."""
RUN_NAME = "demo"
SOURCE = "synthetic"
BRIEFING_WEEKS = (
    (date(2024, 11, 18), date(2024, 11, 24)),
    (date(2025, 3, 24), date(2025, 3, 30)),
)
"""Days with a daily briefing: the week the invented exchange collapses, and the last week."""

_articles = sa.table("articles", sa.column("id", sa.BigInteger), sa.column("url", sa.Text))
_embeddings = sa.table(
    "article_embeddings",
    sa.column("article_id", sa.BigInteger),
    sa.column("model_name", sa.Text),
    sa.column("embedding", Vector()),
)


@dataclass(frozen=True)
class Corpus:
    articles: list[Article]
    embeddings: np.ndarray
    """One row per article, in the same order."""
    model_name: str


def read_corpus(path: Path) -> Corpus:
    table = pq.read_table(path)
    model_name = table.schema.metadata[b"embedding_model"].decode()
    rows = table.drop(["embedding"]).to_pylist()
    articles = [
        Article(
            source=SOURCE,
            url=row["url"],
            title=row["title"],
            published_at=row["published_at"],
            body=row["body"],
            description=row["description"],
            categories=tuple(row["categories"]),
        )
        for row in rows
    ]
    embeddings = np.array(table.column("embedding").to_pylist(), dtype=np.float32)
    return Corpus(articles, embeddings, model_name)


def load_corpus(engine: sa.Engine, corpus: Corpus) -> int:
    """Insert the corpus's articles and their embeddings; returns the articles inserted."""
    report = ingest(engine, corpus.articles)
    vectors = {
        canonical_url(article.url): vector
        for article, vector in zip(corpus.articles, corpus.embeddings, strict=True)
    }
    with engine.begin() as conn:
        ids = conn.execute(
            sa.select(_articles.c.id, _articles.c.url).where(_articles.c.url.in_(list(vectors)))
        ).all()
        if ids:
            conn.execute(
                insert(_embeddings).on_conflict_do_nothing(),
                [
                    {
                        "article_id": row.id,
                        "model_name": corpus.model_name,
                        "embedding": vectors[row.url],
                    }
                    for row in ids
                ],
            )
    return report.inserted


def add_user_topics(engine: sa.Engine, path: Path) -> int:
    """Add the example user topics of `path` whose name is not taken yet; returns how many."""
    entries = yaml.safe_load(path.read_text())["user_topics"]
    added = 0
    with engine.begin() as conn:
        names = {topic.name for topic in user_topic_store.list_topics(conn)}
        for entry in entries:
            if entry["name"] in names:
                continue
            user_topic_store.create_topic(
                conn, entry["name"], entry["description"], normalize_keywords(entry["keywords"])
            )
            added += 1
    return added


def run_demo(engine: sa.Engine, fixture_dir: Path = FIXTURE_DIR) -> None:
    """Load the corpus and run keywords, topics, signals, user topics, labels, interpretations
    and daily briefings on it."""
    corpus = read_corpus(fixture_dir / CORPUS_FILE)
    inserted = load_corpus(engine, corpus)
    logger.info("corpus: %d articles, %d newly inserted", len(corpus.articles), inserted)

    for done in keywords.extract_keywords(engine):
        logger.info("extracted keywords for %d articles", done)

    topics = run_topics(engine, RUN_NAME, Period.WEEK, corpus.model_name, TopicModelConfig())
    logger.info("topics: %d periods processed", topics.periods)
    signals = run_signals(engine, RUN_NAME, SignalConfig())
    logger.info("signals: %s", ", ".join(f"{signals.signals[t]} {t}" for t in SIGNAL_TYPES))

    added = add_user_topics(engine, fixture_dir / USER_TOPICS_FILE)
    user_topics = run_user_topics(engine, RUN_NAME, UserTopicConfig(), SignalConfig())
    logger.info(
        "user topics: %d added, %d computed, %d matched articles, %d shifts",
        added,
        user_topics.topics,
        user_topics.matched,
        user_topics.signals.total(),
    )

    provider = ReplayProvider(REPLAY_MODEL, fixture_dir / REPLAY_DIR)
    labels = run_labels(engine, RUN_NAME, provider)
    logger.info("labels: %d stored, %d failed", labels.stored, labels.failed)
    interpretations = run_interpretations(engine, RUN_NAME, provider, SIGNAL_TYPES)
    logger.info(
        "interpretations: %d stored, %d failed", interpretations.stored, interpretations.failed
    )
    user_interpretations = run_user_interpretations(engine, RUN_NAME, provider, USER_SIGNAL_TYPES)
    logger.info(
        "user-topic interpretations: %d stored, %d failed",
        user_interpretations.stored,
        user_interpretations.failed,
    )
    for since, until in BRIEFING_WEEKS:
        briefings = run_briefings(engine, RUN_NAME, provider, since, until)
        logger.info(
            "briefings %s to %s: %d stored, %d failed",
            since,
            until,
            briefings.stored,
            briefings.failed,
        )
