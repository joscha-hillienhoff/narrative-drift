"""End to end on the test database: a stream with an injected shift, topic runs and signals.

The articles of `shift_stream` are written straight into the database with their keyword text
and embedding, one week per period, then `topics run` and `signals run` process them.
"""

from datetime import date, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from synthetic import FIRST_WEEK, SHIFT_WORDS, shift_stream

from narrative_drift import cli
from narrative_drift.cli import main
from narrative_drift.signals.detect import SignalConfig
from narrative_drift.signals.run import SignalRunError, run_signals
from narrative_drift.topics.model import TopicModelConfig
from narrative_drift.topics.periods import Period
from narrative_drift.topics.run import run_topics

pytestmark = pytest.mark.db

MODEL = "synthetic/shift"
WEEKS = 30
SHIFT_AT = 15
MODEL_CONFIG = TopicModelConfig(
    warmup_articles=80, pca_components=4, epsilon_percentile=30.0, fading_lambda=0.01
)
SIGNAL_CONFIG = SignalConfig(window_periods=4, drift_min_history=6)
SHIFT_WEEK = FIRST_WEEK.date() + timedelta(weeks=SHIFT_AT)


@pytest.fixture
def stream(
    engine: sa.Engine, test_database_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> sa.Engine:
    """The shift stream with keyword text and embeddings, and a weekly topic run `whole`."""
    rows, vectors = [], []
    for week, batch in enumerate(shift_stream(WEEKS, SHIFT_AT)):
        for n, (article_id, text) in enumerate(
            zip(batch.article_ids, batch.keyword_texts, strict=True)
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
        vectors.extend(batch.embeddings)
    articles = sa.table("articles", *(sa.column(name) for name in rows[0]))
    with engine.begin() as conn:
        conn.execute(sa.insert(articles), rows)
        # Publication times are distinct and ascending in the order of `vectors`.
        ids = conn.execute(sa.text("SELECT id FROM articles ORDER BY published_at")).scalars()
        conn.execute(
            sa.text(
                "INSERT INTO article_embeddings (article_id, model_name, embedding) "
                "VALUES (:id, :model, CAST(:embedding AS vector))"
            ),
            [
                {"id": i, "model": MODEL, "embedding": str(v.tolist())}
                for i, v in zip(list(ids), vectors, strict=True)
            ],
        )
    run_topics(engine, "whole", Period.WEEK, MODEL, MODEL_CONFIG)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    monkeypatch.setattr(cli, "SignalConfig", lambda: SIGNAL_CONFIG)
    return engine


def _signals(engine: sa.Engine, run_name: str) -> list[tuple]:
    """Every stored signal of a run with its attribution, independent of row IDs."""
    with engine.connect() as conn:
        return conn.execute(
            sa.text(
                "SELECT o.period_start, l.period_start AS last, r.period_start AS reference, "
                "s.topic_id, s.signal_type, s.score, s.details, "
                "(SELECT array_agg(a.url ORDER BY sa.rank) FROM shift_signal_articles sa "
                " JOIN articles a ON a.id = sa.article_id WHERE sa.signal_id = s.id) AS articles, "
                "(SELECT array_agg(k.change || ':' || k.term ORDER BY k.change, k.term) "
                " FROM shift_signal_keywords k WHERE k.signal_id = s.id) AS keywords "
                "FROM shift_signals s "
                "JOIN topic_checkpoints o ON o.id = s.checkpoint_id "
                "JOIN topic_checkpoints l ON l.id = s.last_checkpoint_id "
                "LEFT JOIN topic_checkpoints r ON r.id = s.reference_checkpoint_id "
                "WHERE o.run_name = :run ORDER BY o.period_start, s.topic_id, s.signal_type"
            ),
            {"run": run_name},
        ).all()


def _drift(engine: sa.Engine, run_name: str) -> list[tuple]:
    return [s for s in _signals(engine, run_name) if s.signal_type == "drift"]


def test_signals_run_detects_the_injected_shift(
    stream: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    assert main(["signals", "run", "--run", "whole"]) == 0
    assert f"processed {WEEKS} checkpoints: 2 birth, 0 death" in caplog.text

    (drift,) = _drift(stream, "whole")
    assert SHIFT_WEEK <= drift.period_start.date() <= SHIFT_WEEK + timedelta(weeks=3)
    assert drift.last > drift.period_start  # one episode over several weeks
    assert (drift.period_start - drift.reference).days == 7 * SIGNAL_CONFIG.window_periods
    # Every attributed article was published after the shift, and the new words entered.
    published = _published(stream, drift.articles)
    assert len(published) == SIGNAL_CONFIG.top_articles
    assert all(day >= SHIFT_WEEK for day in published)
    entered = {k.split(":")[1] for k in drift.keywords if k.startswith("entered:")}
    assert entered and entered <= set(SHIFT_WORDS)

    births = [s for s in _signals(stream, "whole") if s.signal_type == "birth"]
    assert [b.period_start.date() for b in births] == [FIRST_WEEK.date()] * 2
    assert all(b.reference is None and b.articles for b in births)


def _published(engine: sa.Engine, urls: list[str]) -> list[date]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.text("SELECT published_at FROM articles WHERE url = ANY(:urls)"), {"urls": urls}
        ).scalars()
        return [row.date() for row in rows]


def test_signals_run_is_idempotent(stream: sa.Engine, caplog: pytest.LogCaptureFixture) -> None:
    first = run_signals(stream, "whole", SIGNAL_CONFIG)
    assert first.checkpoints == WEEKS
    stored = _signals(stream, "whole")
    caplog.set_level("INFO")
    assert main(["signals", "run", "--run", "whole"]) == 0
    assert "all 30 checkpoints of run 'whole' are processed" in caplog.text
    assert _signals(stream, "whole") == stored


def test_resumed_detection_matches_an_uninterrupted_one(stream: sa.Engine) -> None:
    run_signals(stream, "whole", SIGNAL_CONFIG)
    (drift,) = _drift(stream, "whole")
    # Stop the split run inside the drift episode, so that resuming must extend it.
    stop = drift.period_start.date() + timedelta(days=6)
    run_topics(stream, "split", Period.WEEK, MODEL, MODEL_CONFIG, until=stop)
    run_signals(stream, "split", SIGNAL_CONFIG)
    (partial,) = _drift(stream, "split")
    assert partial.last == partial.period_start
    run_topics(stream, "split", Period.WEEK, MODEL, MODEL_CONFIG)
    assert run_signals(stream, "split", SIGNAL_CONFIG).checkpoints > 0
    assert _signals(stream, "split") == _signals(stream, "whole")


def test_changed_parameters_need_a_recompute(stream: sa.Engine) -> None:
    run_signals(stream, "whole", SIGNAL_CONFIG)
    stored = _signals(stream, "whole")
    other = SignalConfig(window_periods=4, drift_min_history=6, top_articles=2)
    with pytest.raises(SignalRunError, match="other parameters"):
        run_signals(stream, "whole", other)
    assert run_signals(stream, "whole", other, recompute=True).checkpoints == WEEKS
    assert all(len(s.articles or []) <= 2 for s in _signals(stream, "whole"))
    run_signals(stream, "whole", SIGNAL_CONFIG, recompute=True)
    assert _signals(stream, "whole") == stored


def test_signals_list_prints_a_table(stream: sa.Engine, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["signals", "run", "--run", "whole"]) == 0
    capsys.readouterr()
    assert main(["signals", "list", "--run", "whole"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "period",
        "until",
        "topic",
        "type",
        "score",
        "keywords",
        "top",
        "article",
    ]
    assert len(lines) == 1 + len(_signals(stream, "whole"))

    assert main(["signals", "list", "--run", "whole", "--type", "drift"]) == 0
    _, row = capsys.readouterr().out.splitlines()
    assert " drift " in row
    assert any(f"+{word}" in row for word in SHIFT_WORDS)
    assert "Invented shift story" in row

    assert main(["signals", "list", "--run", "whole", "--type", "death"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_unknown_runs_are_reported(stream: sa.Engine, capsys: pytest.CaptureFixture[str]) -> None:
    for command in (["signals", "run"], ["signals", "list"]):
        with pytest.raises(SystemExit) as exit_info:
            main([*command, "--run", "missing"])
        assert exit_info.value.code == 1
        assert "'missing' has no checkpoints" in capsys.readouterr().err
