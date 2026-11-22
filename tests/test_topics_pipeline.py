"""End to end on the test database: ingest, keywords, embed, topic runs, resume and quality."""

from datetime import date, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from synthetic import THEME_SCHEDULE, THEMES, HashingEncoder, theme_articles

from narrative_drift import cli, embed
from narrative_drift.cli import main
from narrative_drift.ingest import ingest
from narrative_drift.topics.model import TopicModelConfig
from narrative_drift.topics.periods import Period
from narrative_drift.topics.run import TopicRunError, run_topics

pytestmark = pytest.mark.db

MODEL = "synthetic/hashing"
CONFIG = TopicModelConfig(
    warmup_articles=60, pca_components=4, epsilon_percentile=5.0, fading_lambda=0.02
)
WEEKS = len(THEME_SCHEDULE)
WEEK_STARTS = [date(2024, 1, 1) + timedelta(weeks=week) for week in range(WEEKS)]
N_ARTICLES = sum(sum(week.values()) for week in THEME_SCHEDULE)


@pytest.fixture
def prepared(
    engine: sa.Engine, test_database_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> sa.Engine:
    """Synthetic articles with keyword text and stub embeddings, prepared through the CLI."""
    ingest(engine, theme_articles())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    monkeypatch.setenv("NARRATIVE_DRIFT_EMBEDDING_MODEL", MODEL)
    monkeypatch.setenv("NARRATIVE_DRIFT_EMBEDDING_REVISION", "unused")
    monkeypatch.setattr(embed, "SentenceTransformerEncoder", lambda *_: HashingEncoder())
    monkeypatch.setattr(cli, "TopicModelConfig", lambda: CONFIG)
    assert main(["keywords", "--batch-size", "50"]) == 0
    assert main(["embed", "--batch-size", "50"]) == 0
    return engine


def _scalar(engine: sa.Engine, sql: str, **params: object) -> object:
    with engine.connect() as conn:
        return conn.execute(sa.text(sql), params).scalar_one()


def _topic_states(engine: sa.Engine, run_name: str) -> list[tuple]:
    with engine.connect() as conn:
        return conn.execute(
            sa.text(
                "SELECT c.period_start, s.topic_id, s.article_count, s.status, s.macro_id, "
                "s.keywords, s.centroid::text FROM topic_states s "
                "JOIN topic_checkpoints c ON c.id = s.checkpoint_id "
                "WHERE c.run_name = :run ORDER BY c.period_start, s.topic_id"
            ),
            {"run": run_name},
        ).all()


def test_prepared_articles_have_keyword_text_and_embeddings(prepared: sa.Engine) -> None:
    missing = "SELECT count(*) FROM articles WHERE keyword_text IS NULL OR keyword_text = ''"
    assert _scalar(prepared, missing) == 0
    embedded = "SELECT count(*) FROM article_embeddings WHERE model_name = :model"
    assert _scalar(prepared, embedded, model=MODEL) == N_ARTICLES


def test_weekly_run_writes_checkpoints_states_and_assignments(
    prepared: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    assert main(["topics", "run", "--run", "weekly"]) == 0
    assert f"processed {WEEKS} periods (0 empty skipped): {N_ARTICLES} articles" in caplog.text

    with prepared.connect() as conn:
        checkpoints = conn.execute(
            sa.text(
                "SELECT period_start, period_end, params FROM topic_checkpoints "
                "WHERE run_name = 'weekly' ORDER BY period_start"
            )
        ).all()
    assert [c.period_start.date() for c in checkpoints] == WEEK_STARTS
    assert all((c.period_end - c.period_start).days == 7 for c in checkpoints)
    assert checkpoints[0].params["embedding_model"] == MODEL
    assert checkpoints[0].params["period"] == "week"

    assert _scalar(prepared, "SELECT count(*) FROM topic_assignments") == N_ARTICLES
    assigned = _scalar(
        prepared, "SELECT count(*) FROM topic_assignments WHERE topic_id IS NOT NULL"
    )
    per_topic = _scalar(prepared, "SELECT sum(article_count) FROM topic_states")
    assert assigned == per_topic

    # The garden theme starts in week four: no garden topic exists before it.
    states = _topic_states(prepared, "weekly")
    garden_words = set(THEMES["garden"])

    def is_garden(keywords: list[dict]) -> bool:
        return bool(keywords) and keywords[0]["term"] in garden_words

    first_garden = min(s.period_start.date() for s in states if is_garden(s.keywords))
    assert first_garden == date(2024, 1, 22)
    assert any(s.status == "retired" for s in states)


def test_resumed_run_matches_an_uninterrupted_one(prepared: sa.Engine) -> None:
    run_topics(prepared, "whole", Period.WEEK, MODEL, CONFIG)

    first = run_topics(prepared, "split", Period.WEEK, MODEL, CONFIG, until=date(2024, 1, 23))
    assert first.periods == 3  # the week of 2024-01-22 is not complete by the 23rd
    second = run_topics(prepared, "split", Period.WEEK, MODEL, CONFIG)
    assert second.resumed_from == date(2024, 1, 22)
    assert second.periods == WEEKS - 3

    assert _topic_states(prepared, "split") == _topic_states(prepared, "whole")
    # Nothing left to do.
    assert run_topics(prepared, "split", Period.WEEK, MODEL, CONFIG).periods == 0


def test_a_run_keeps_its_parameters(prepared: sa.Engine) -> None:
    run_topics(prepared, "fixed", Period.WEEK, MODEL, CONFIG, until=date(2024, 1, 14))
    with pytest.raises(TopicRunError, match="other parameters"):
        run_topics(prepared, "fixed", Period.DAY, MODEL, CONFIG)
    with pytest.raises(TopicRunError, match="omit --since"):
        run_topics(prepared, "fixed", Period.WEEK, MODEL, CONFIG, since=date(2024, 1, 1))


def test_missing_inputs_are_reported(
    engine: sa.Engine,
    test_database_url: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ingest(engine, theme_articles([{"bakery": 3}]))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    with pytest.raises(SystemExit) as exit_info:
        main(["topics", "run"])
    assert exit_info.value.code == 1
    assert "run `narrative-drift keywords` and `narrative-drift embed` first" in (
        capsys.readouterr().err
    )


def test_quality_prints_one_row_per_checkpoint(
    prepared: sa.Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    run_topics(prepared, "default", Period.WEEK, MODEL, CONFIG)
    capsys.readouterr()
    assert main(["topics", "quality"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "period",
        "articles",
        "topics",
        "outliers",
        "silhouette",
        "davies-bouldin",
        "ari",
    ]
    rows = [line.split() for line in lines[1:]]
    assert [row[0] for row in rows] == [start.isoformat() for start in WEEK_STARTS]
    assert sum(int(row[1]) for row in rows) == N_ARTICLES
    assert rows[0][6] == "-"  # no previous checkpoint
    for row in rows:
        assert 0 <= float(row[3]) <= 1
        assert -1 <= float(row[4]) <= 1
        assert float(row[5]) >= 0
    for row in rows[1:]:
        assert -1 <= float(row[6]) <= 1


def test_quality_of_an_unknown_run(prepared: sa.Engine, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["topics", "quality", "--run", "missing"])
    assert exit_info.value.code == 1
    assert "has no checkpoints" in capsys.readouterr().err
