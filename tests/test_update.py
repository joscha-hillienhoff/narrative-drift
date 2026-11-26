"""Continuing a run with new days, end to end on the test database.

The shift stream of `test_signals_pipeline` arrives in two parts: a run `live` is computed over
the first weeks, the remaining weeks are added, and `update` continues the run. A run `whole`
computed over all weeks at once must hold the same results.
"""

import json
import pickle
from datetime import timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from synthetic import FIRST_WEEK, insert_shift_stream, shift_stream
from test_llm_briefing import Scribe
from test_signals_pipeline import MODEL, MODEL_CONFIG, SHIFT_AT, SIGNAL_CONFIG, WEEKS, _signals
from test_topics_pipeline import _topic_states
from test_user_topics_pipeline import KEYWORDS

from narrative_drift import cli
from narrative_drift.cli import main
from narrative_drift.llm.calls import CallReport
from narrative_drift.llm.providers import Completion
from narrative_drift.topics.model import TopicModelConfig
from narrative_drift.topics.store import deserialize
from narrative_drift.update import BRIEFING, update_run
from narrative_drift.user_topics import store as user_store
from narrative_drift.user_topics.run import UserTopicConfig

pytestmark = pytest.mark.db

SPLIT_AT = 12
"""Weeks of the first part, well past the warm-up and before the shift."""


@pytest.fixture
def live(
    engine: sa.Engine, test_database_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> sa.Engine:
    """The run `live` with its signals and a user topic, over the first `SPLIT_AT` weeks; the
    remaining weeks are in the database too, as if ingested since."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    monkeypatch.setenv("NARRATIVE_DRIFT_EMBEDDING_MODEL", MODEL)
    monkeypatch.setattr(cli, "TopicModelConfig", lambda: MODEL_CONFIG)
    monkeypatch.setattr(cli, "SignalConfig", lambda: SIGNAL_CONFIG)
    batches = shift_stream(WEEKS, SHIFT_AT)
    insert_shift_stream(engine, MODEL, batches[:SPLIT_AT])
    with engine.begin() as conn:
        user_store.create_topic(conn, "Bakery", "An invented bakery.", KEYWORDS)
    for command in ("topics", "signals", "user-topics"):
        assert main([command, "run", "--run", "live"]) == 0
    insert_shift_stream(engine, MODEL, batches[SPLIT_AT:], first_week=SPLIT_AT)
    return engine


def _rows(engine: sa.Engine, query: str, **params: object) -> list[tuple]:
    with engine.connect() as conn:
        return [tuple(row) for row in conn.execute(sa.text(query), params)]


def _state(blob: bytes) -> list[bytes]:
    """A checkpoint's model state, each field pickled on its own, so that equal values compare
    equal byte for byte. Pickled as a whole, two equal states can differ in which strings they
    share, and the keyword analyzer, a method of the fitted scikit-learn vectorizer, records the
    memory address of its stop-word list; it is compared by what it makes of a text instead."""
    state = deserialize(blob)
    vocabulary = vars(state.vocabulary)
    tokens = vocabulary.pop("analyzer")("The bread and the oven left in a rocket, news says.")
    fields = {**vars(state), **vocabulary, **vars(state.denstream), "tokens": tokens}
    del fields["vocabulary"], fields["denstream"]
    return [pickle.dumps((name, value)) for name, value in sorted(fields.items())]


def _results(engine: sa.Engine, run_name: str) -> dict[str, list[tuple]]:
    """Everything a run stores per checkpoint, independent of row IDs."""
    run = {"run": run_name}
    checkpoints = _rows(
        engine,
        "SELECT period_start, period_end, params, model_state FROM topic_checkpoints "
        "WHERE run_name = :run ORDER BY period_start",
        **run,
    )
    return {
        "checkpoints": [(*row[:3], _state(bytes(row[3]))) for row in checkpoints],
        "topic_states": _topic_states(engine, run_name),
        "assignments": _rows(
            engine,
            "SELECT c.period_start, a.url, t.topic_id, t.distance FROM topic_assignments t "
            "JOIN topic_checkpoints c ON c.id = t.checkpoint_id "
            "JOIN articles a ON a.id = t.article_id WHERE c.run_name = :run ORDER BY 1, 2",
            **run,
        ),
        "signals": [tuple(row) for row in _signals(engine, run_name)],
        "signal_checkpoints": _rows(
            engine,
            "SELECT c.period_start, s.params FROM signal_checkpoints s "
            "JOIN topic_checkpoints c ON c.id = s.checkpoint_id WHERE c.run_name = :run "
            "ORDER BY 1",
            **run,
        ),
        "user_topic_runs": _rows(
            engine,
            "SELECT user_topic_id, keyword_articles, matched_articles, threshold, params "
            "FROM user_topic_runs WHERE run_name = :run",
            **run,
        ),
        "user_topic_articles": _rows(
            engine,
            "SELECT c.period_start, a.url, m.distance, m.keyword_hit FROM user_topic_articles m "
            "JOIN topic_checkpoints c ON c.id = m.checkpoint_id "
            "JOIN articles a ON a.id = m.article_id WHERE c.run_name = :run ORDER BY 1, 2",
            **run,
        ),
        "user_topic_states": _rows(
            engine,
            "SELECT c.period_start, s.article_count, s.window_articles, s.mean_distance, "
            "s.keywords FROM user_topic_states s "
            "JOIN topic_checkpoints c ON c.id = s.checkpoint_id WHERE c.run_name = :run "
            "ORDER BY 1",
            **run,
        ),
        "user_topic_signals": _rows(
            engine,
            "SELECT o.period_start, l.period_start, s.signal_type, s.score, s.details, "
            "(SELECT array_agg(a.url ORDER BY x.rank) FROM user_topic_signal_articles x "
            " JOIN articles a ON a.id = x.article_id WHERE x.signal_id = s.id), "
            "(SELECT array_agg(k.change || ':' || k.term ORDER BY k.change, k.term) "
            " FROM user_topic_signal_keywords k WHERE k.signal_id = s.id) "
            "FROM user_topic_signals s JOIN topic_checkpoints o ON o.id = s.checkpoint_id "
            "JOIN topic_checkpoints l ON l.id = s.last_checkpoint_id WHERE o.run_name = :run "
            "ORDER BY 1, 3",
            **run,
        ),
    }


def _snapshot(engine: sa.Engine) -> list[tuple]:
    """Every row a run writes, with row IDs and write times, to see that nothing changed."""
    tables = (
        "topic_checkpoints",
        "topic_states",
        "topic_assignments",
        "signal_checkpoints",
        "shift_signals",
        "shift_signal_articles",
        "shift_signal_keywords",
        "user_topic_runs",
        "user_topic_articles",
        "user_topic_states",
        "user_topic_signals",
        "daily_briefings",
        "llm_calls",
    )
    digest = "SELECT md5(string_agg(t::text, ',' ORDER BY t::text)) FROM {} t"
    return [(table, *_rows(engine, digest.format(table))) for table in tables]


def test_a_continued_run_equals_one_computed_at_once(
    live: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    assert main(["update", "--run", "live"]) == 0
    assert f"topics: {WEEKS - SPLIT_AT} new periods (0 empty skipped)" in caplog.text
    assert f"signals: {WEEKS - SPLIT_AT} new checkpoints" in caplog.text
    assert "user topics: 1 recomputed" in caplog.text
    last_day = (FIRST_WEEK + timedelta(weeks=WEEKS, days=-1)).date()
    assert f"run 'live' is processed up to {last_day}" in caplog.text

    for command in ("topics", "signals", "user-topics"):
        assert main([command, "run", "--run", "whole"]) == 0
    live_results, whole = _results(live, "live"), _results(live, "whole")
    assert len(live_results["checkpoints"]) == WEEKS
    # The shift after the split is found in both.
    assert any(row[4] == "drift" for row in whole["signals"])
    assert live_results["user_topic_signals"]
    for name, rows in whole.items():
        assert live_results[name] == rows, name


def test_an_update_without_new_days_changes_nothing(
    live: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    assert main(["update", "--run", "live"]) == 0
    before = _snapshot(live)
    caplog.set_level("INFO")
    assert main(["update", "--run", "live"]) == 0
    assert "topics: 0 new periods" in caplog.text
    assert "signals: 0 new checkpoints" in caplog.text
    assert "user topics: 0 recomputed" in caplog.text
    assert _snapshot(live) == before


def test_an_update_stops_at_until_and_continues_from_there(live: sa.Engine) -> None:
    until = (FIRST_WEEK + timedelta(weeks=20, days=-1)).date()
    assert main(["update", "--run", "live", "--until", until.isoformat()]) == 0
    assert len(_results(live, "live")["checkpoints"]) == 20
    assert main(["update", "--run", "live"]) == 0
    assert len(_results(live, "live")["checkpoints"]) == WEEKS


def test_an_update_catches_up_user_topics_changed_or_added_since(live: sa.Engine) -> None:
    assert main(["update", "--run", "live"]) == 0
    with live.begin() as conn:
        added = user_store.create_topic(conn, "Rockets", "", ["rocket", "payload"]).id
    report = update_run(live, "live", MODEL, MODEL_CONFIG, SIGNAL_CONFIG, UserTopicConfig())
    assert report.topics.periods == 0
    assert report.user_topics.topics == 1
    with live.connect() as conn:
        assert added in user_store.run_results(conn, "live")


def test_an_update_briefs_the_days_after_the_last_briefing(live: sa.Engine) -> None:
    scribe = Scribe("T1")
    config = (MODEL, MODEL_CONFIG, SIGNAL_CONFIG, UserTopicConfig())
    first = update_run(live, "live", *config, provider=scribe, steps=(BRIEFING,), limit=3)
    # A run without briefings is briefed from the first new day; --limit stops the requests.
    assert first.llm[BRIEFING] == CallReport(called=3, stored=3)
    days = _rows(live, "SELECT day FROM daily_briefings ORDER BY day")
    new_from = FIRST_WEEK.date() + timedelta(weeks=SPLIT_AT)
    assert [day for (day,) in days] == [new_from + timedelta(days=n) for n in range(3)]

    # The next update catches up from the day after the last briefing, to the run's end.
    second = update_run(live, "live", *config, provider=scribe, steps=(BRIEFING,))
    expected = (WEEKS - SPLIT_AT) * 7 - 3
    assert second.llm[BRIEFING] == CallReport(called=expected, stored=expected)
    third = update_run(live, "live", *config, provider=scribe, steps=(BRIEFING,))
    assert third.llm[BRIEFING] == CallReport()


def test_the_llm_steps_run_with_the_chosen_provider(
    live: sa.Engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Unanswered:
        """Answers no prompt usefully; every request is counted as failed."""

        name, model = "ollama", "hand-written"

        def complete(self, prompt: str, prompt_version: str) -> Completion:
            return Completion(json.dumps({}), 10, 1, 0.0, 1.0, cache_hit=False)

    monkeypatch.setattr(cli.providers, "make_provider", lambda *_, **__: Unanswered())
    caplog.set_level("INFO")
    argv = ["update", "--run", "live", "--label", "--interpret", "--briefing", "--limit", "2"]
    assert main(argv) == 0
    for step in ("label", "interpret", "briefing"):
        assert f"{step}: 0 stored, 2 failed" in caplog.text


def test_an_unknown_run_is_refused(live: sa.Engine, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["update", "--run", "nope"])
    assert exit_info.value.code == 1
    assert "run 'nope' has no saved state to continue" in capsys.readouterr().err


def test_a_run_with_other_settings_is_refused(
    live: sa.Engine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _snapshot(live)
    other = TopicModelConfig(**{**MODEL_CONFIG.to_dict(), "pca_components": 5})
    monkeypatch.setattr(cli, "TopicModelConfig", lambda: other)
    with pytest.raises(SystemExit):
        main(["update", "--run", "live"])
    assert "config.pca_components: 4, now 5" in capsys.readouterr().err

    monkeypatch.setattr(cli, "TopicModelConfig", lambda: MODEL_CONFIG)
    monkeypatch.setenv("NARRATIVE_DRIFT_EMBEDDING_MODEL", "synthetic/other")
    with pytest.raises(SystemExit):
        main(["update", "--run", "live"])
    error = capsys.readouterr().err
    assert "run 'live' was computed with other settings" in error
    assert "embedding_model: 'synthetic/shift', now 'synthetic/other'" in error
    assert _snapshot(live) == before


def test_a_run_whose_saved_state_cannot_be_loaded_is_refused(
    live: sa.Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    with live.begin() as conn:
        conn.execute(
            sa.text(
                "UPDATE topic_checkpoints SET model_state = 'damaged' WHERE id = "
                "(SELECT max(id) FROM topic_checkpoints WHERE run_name = 'live')"
            )
        )
    with pytest.raises(SystemExit):
        main(["update", "--run", "live"])
    assert "the saved model state of run 'live' cannot be loaded" in capsys.readouterr().err
