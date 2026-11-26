"""Daily briefings of the shift stream, end to end on the test database.

The stream of `test_signals_pipeline` with its signals, labels and interpretations (the replay
files of `test_llm_pipeline`). The briefing replies come from a stub model that names the
references it is told to, so the tests can check what is stored for each.
"""

# The fixtures `seeded` and `stream` are imported from the modules that define them.
# ruff: noqa: F811

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from test_api import RUN, seeded  # noqa: F401
from test_llm_user_interpretations import Analyst
from test_signals_pipeline import SIGNAL_CONFIG, stream  # noqa: F401

from narrative_drift.cli import main
from narrative_drift.llm.briefing import days, run_briefings
from narrative_drift.llm.briefing_store import RunPeriod
from narrative_drift.llm.calls import CallReport
from narrative_drift.llm.interpret import run_user_interpretations
from narrative_drift.llm.providers import Completion, RecordingProvider
from narrative_drift.signals.run import run_signals
from narrative_drift.user_topics import store as user_store
from narrative_drift.user_topics.run import UserTopicConfig, run_user_topics

pytestmark = pytest.mark.db


class Scribe:
    """Answers every prompt with a briefing that names `references`, and keeps the prompts."""

    name, model = "ollama", "hand-written"

    def __init__(self, *references: str) -> None:
        self.references = list(references)
        self.prompts: list[str] = []

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        self.prompts.append(prompt)
        reply = {
            "headline": "An invented day of bread and rockets.",
            "news_overview": "Invented bakeries led the day.",
            "shifts_summary": "One invented topic drifted towards rockets.",
            "outliers_summary": "One invented outlier.",
            "references": self.references,
        }
        return Completion(json.dumps(reply), 120, 40, 0.0, 15.0, cache_hit=False)


def _rows(engine: sa.Engine, query: str, **params: object) -> list[sa.Row]:
    with engine.connect() as conn:
        return conn.execute(sa.text(query), params).all()


def _drift(engine: sa.Engine) -> sa.Row:
    (row,) = _rows(
        engine,
        "SELECT s.id, c.period_start::date AS onset, i.after_summary FROM shift_signals s "
        "JOIN topic_checkpoints c ON c.id = s.checkpoint_id "
        "JOIN shift_interpretations i ON i.signal_id = s.id WHERE s.signal_type = 'drift'",
    )
    return row


BRIEFINGS = (
    "SELECT b.*, k.provider, k.model, k.purpose, k.prompt_version, k.input_tokens "
    "FROM daily_briefings b JOIN llm_calls k ON k.id = b.llm_call_id ORDER BY b.day"
)
ITEMS = "SELECT * FROM daily_briefing_items ORDER BY kind, rank"


def test_a_briefing_is_built_from_the_day_and_its_window(seeded: sa.Engine) -> None:
    drift = _drift(seeded)
    scribe = Scribe("T1", "S1", "T42")
    report = run_briefings(seeded, RUN, scribe, drift.onset, drift.onset)
    assert report == CallReport(called=1, stored=1)

    (prompt,) = scribe.prompts
    assert f"for Monday {drift.onset}" in prompt
    assert "- [T1] " in prompt and "articles): Invented shift story" in prompt
    assert f"period starting {drift.onset}: drift, classified as a content shift" in prompt
    assert f"After: {drift.after_summary}" in prompt

    (briefing,) = _rows(seeded, BRIEFINGS)
    assert briefing.day == drift.onset
    assert briefing.headline == "An invented day of bread and rockets."
    assert (briefing.purpose, briefing.prompt_version) == ("daily_briefing", "briefing-v2")
    assert (briefing.provider, briefing.model, briefing.input_tokens) == (
        "ollama",
        "hand-written",
        120,
    )
    # T42 was not in the prompt: it is dropped, counted and flagged.
    assert (briefing.unknown_references, briefing.low_grounding) == (1, True)

    items = _rows(seeded, ITEMS)
    topics = [item for item in items if item.kind == "topic"]
    shifts = [item for item in items if item.kind == "shift"]
    assert [t.rank for t in topics] == list(range(1, len(topics) + 1))
    assert sum(t.article_count for t in topics) <= briefing.article_count - briefing.outlier_count
    assert [t.cited for t in topics] == [True] + [False] * (len(topics) - 1)
    assert drift.id in {s.signal_id for s in shifts}
    assert [s.cited for s in shifts] == [True] + [False] * (len(shifts) - 1)
    # Only interpreted signals are inputs.
    interpreted = {
        row.signal_id for row in _rows(seeded, "SELECT signal_id FROM shift_interpretations")
    }
    assert {s.signal_id for s in shifts} <= interpreted
    outliers = [item for item in items if item.kind == "outlier"]
    assert len(outliers) == min(briefing.outlier_count, 40)


def test_the_window_ends_seven_days_after_the_onset_period(seeded: sa.Engine) -> None:
    drift = _drift(seeded)
    # The onset period is the week from `onset`; the window of a day is it and the 6 before.
    last_inside, first_outside = drift.onset + timedelta(days=12), drift.onset + timedelta(days=13)
    scribe = Scribe("T1")
    run_briefings(seeded, RUN, scribe, last_inside, first_outside)
    inside, outside = scribe.prompts
    assert f"period starting {drift.onset}: drift" in inside
    assert f"period starting {drift.onset}: drift" not in outside
    briefings = _rows(seeded, BRIEFINGS)
    assert [b.low_grounding for b in briefings] == [False, False]


def test_the_default_is_the_latest_period_and_runs_are_idempotent(seeded: sa.Engine) -> None:
    (latest,) = _rows(
        seeded,
        "SELECT period_start::date AS start FROM topic_checkpoints "
        "WHERE run_name = :run ORDER BY period_end DESC LIMIT 1",
        run=RUN,
    )
    (with_articles,) = _rows(
        seeded,
        "SELECT count(DISTINCT (a.published_at AT TIME ZONE 'UTC')::date) FROM articles a "
        "WHERE a.published_at >= :start AND a.published_at < :end",
        start=latest.start,
        end=latest.start + timedelta(days=7),
    )
    report = run_briefings(seeded, RUN, Scribe("T1"))
    assert report.stored == with_articles[0]
    assert report.skipped == 7 - with_articles[0]
    briefings = _rows(seeded, BRIEFINGS)
    assert all(latest.start <= b.day < latest.start + timedelta(days=7) for b in briefings)

    again = run_briefings(seeded, RUN, Scribe("T1"))
    assert (again.existing, again.called) == (report.stored, 0)

    regenerated = run_briefings(seeded, RUN, Scribe("T1", "T2"), regenerate=True)
    assert regenerated.stored == report.stored
    renewed = _rows(seeded, BRIEFINGS)
    assert len(renewed) == len(briefings)
    assert {b.llm_call_id for b in renewed}.isdisjoint({b.llm_call_id for b in briefings})
    assert len(_rows(seeded, "SELECT 1 FROM daily_briefing_items WHERE cited")) >= len(renewed)


def test_limit_and_resume(seeded: sa.Engine) -> None:
    onset = _drift(seeded).onset
    week = (onset, onset + timedelta(days=6))
    assert run_briefings(seeded, RUN, Scribe("T1"), *week, limit=2).stored == 2
    resumed = run_briefings(seeded, RUN, Scribe("T1"), *week)
    assert resumed.existing == 2
    assert len(_rows(seeded, BRIEFINGS)) == 2 + resumed.stored


def test_an_unusable_reply_is_paid_for_but_not_stored(seeded: sa.Engine) -> None:
    class Rambling:
        name, model = "ollama", "rambling-model"

        def complete(self, prompt: str, prompt_version: str) -> Completion:
            return Completion("It was a day.", 300, 5, 0.0, 80.0, cache_hit=False)

    onset = _drift(seeded).onset
    report = run_briefings(seeded, RUN, Rambling(), onset, onset)
    assert (report.called, report.failed, report.stored) == (1, 1, 0)
    assert _rows(seeded, "SELECT purpose FROM llm_calls WHERE model = 'rambling-model'") == [
        ("daily_briefing",)
    ]
    assert _rows(seeded, BRIEFINGS) == []


def test_recomputing_the_signals_removes_the_briefings(seeded: sa.Engine) -> None:
    onset = _drift(seeded).onset
    run_briefings(seeded, RUN, Scribe("T1"), onset, onset)
    run_signals(seeded, RUN, SIGNAL_CONFIG, recompute=True)
    assert _rows(seeded, BRIEFINGS) == []
    assert _rows(seeded, ITEMS) == []


def test_the_cli_generates_and_regenerates_from_recorded_replies(
    seeded: sa.Engine,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    onset = str(_drift(seeded).onset)
    replies = tmp_path / "replies"
    run_briefings(
        seeded,
        RUN,
        RecordingProvider(Scribe("T1", "S1"), replies),
        date.fromisoformat(onset),
        date.fromisoformat(onset),
    )
    monkeypatch.setenv("NARRATIVE_DRIFT_LLM_REPLAY_DIR", str(replies))
    caplog.set_level("INFO")
    command = ["briefing", "--run", RUN, "--since", onset, "--until", onset]
    assert main(command) == 0
    assert "briefings: 0 stored, 0 failed, 1 already present, 0 not eligible" in caplog.text
    caplog.clear()
    assert main([*command, "--regenerate"]) == 0
    assert "briefings: 1 stored, 0 failed, 0 already present, 0 not eligible" in caplog.text
    (briefing,) = _rows(seeded, BRIEFINGS)
    assert (briefing.provider, briefing.purpose, briefing.low_grounding) == (
        "replay",
        "daily_briefing",
        False,
    )

    capsys.readouterr()
    assert main(["llm", "costs"]) == 0
    assert "daily_briefing" in capsys.readouterr().out

    with pytest.raises(SystemExit) as exit_info:
        main(["briefing", "--run", RUN, "--since", "2024-02-02", "--until", "2024-02-01"])
    assert exit_info.value.code == 2
    with pytest.raises(SystemExit) as exit_info:
        main(["briefing", "--run", "missing"])
    assert exit_info.value.code == 1
    assert "'missing' has no checkpoints" in capsys.readouterr().err


def with_user_topic(engine: sa.Engine) -> date:
    """Define a user topic on the bakery theme and match it; returns its drift's onset."""
    with engine.begin() as conn:
        user_store.create_topic(conn, "Bakery", "An invented bakery.", ["bread", "oven"])
    run_user_topics(engine, RUN, UserTopicConfig(), SIGNAL_CONFIG)
    ((onset,),) = _rows(
        engine,
        "SELECT c.period_start::date FROM user_topic_signals s "
        "JOIN topic_checkpoints c ON c.id = s.checkpoint_id WHERE s.signal_type = 'drift'",
    )
    return onset


def _reference(prompt: str, fragment: str) -> str:
    """The reference of the prompt's input line that contains `fragment`."""
    (line,) = [line for line in prompt.splitlines() if line.startswith("- [") and fragment in line]
    return line[3 : line.index("]")]


USER_ITEMS = (
    "SELECT i.kind, i.rank, i.cited, i.user_topic_id, c.period_start::date AS onset, "
    "i.signal_type, i.article_count FROM daily_briefing_items i "
    "LEFT JOIN topic_checkpoints c ON c.id = i.shift_checkpoint_id "
    "WHERE i.kind IN ('user_topic', 'user_shift') ORDER BY i.kind"
)


def test_user_topics_and_their_shifts_are_inputs(seeded: sa.Engine) -> None:
    onset = with_user_topic(seeded)
    first = Scribe()
    run_briefings(seeded, RUN, first, onset, onset)
    (prompt,) = first.prompts
    # The user topic competes for the most active places, and its shift is not interpreted.
    topic_ref = _reference(prompt, "Bakery (followed by the user) (")
    shift_ref = _reference(prompt, "Bakery (followed by the user), period starting")
    assert topic_ref.startswith("T") and shift_ref.startswith("S")
    assert f"period starting {onset}: drift, not interpreted. Keywords gained: " in prompt
    assert "Topics marked as followed by the user were defined by the user" in prompt
    assert "Shifts of topics followed by the user that were not interpreted" in prompt

    run_briefings(seeded, RUN, Scribe(topic_ref, shift_ref), onset, onset, regenerate=True)
    (user_topic_id,) = _rows(seeded, "SELECT id FROM user_topics").pop()
    user_shift, user_topic = _rows(seeded, USER_ITEMS)
    assert (user_topic.kind, user_topic.rank, user_topic.cited) == (
        "user_topic",
        int(topic_ref[1:]),
        True,
    )
    assert (user_topic.user_topic_id, user_topic.article_count > 0) == (user_topic_id, True)
    assert (user_shift.kind, user_shift.rank, user_shift.cited) == (
        "user_shift",
        int(shift_ref[1:]),
        True,
    )
    assert (user_shift.user_topic_id, user_shift.onset, user_shift.signal_type) == (
        user_topic_id,
        onset,
        "drift",
    )

    # Recomputing the user topic replaces its signals, but the briefing keeps the shift by key;
    # deleting the user topic removes it from the briefing.
    run_user_topics(seeded, RUN, UserTopicConfig(), SIGNAL_CONFIG)
    assert len(_rows(seeded, USER_ITEMS)) == 2
    with seeded.begin() as conn:
        assert user_store.delete_topic(conn, user_topic_id)
    assert _rows(seeded, USER_ITEMS) == []
    assert len(_rows(seeded, BRIEFINGS)) == 1


def test_an_interpreted_user_topic_shift_is_briefed_with_its_interpretation(
    seeded: sa.Engine,
) -> None:
    onset = with_user_topic(seeded)
    run_user_interpretations(seeded, RUN, Analyst(), ["drift"])
    scribe = Scribe()
    run_briefings(seeded, RUN, scribe, onset, onset)
    (prompt,) = scribe.prompts
    assert (
        f"Bakery (followed by the user), period starting {onset}: drift, classified as a content "
        "shift (a new event or subject). Before: The bakery topic covered bread and ovens. "
        "After: It now covers rocket launches."
    ) in prompt
    assert "not interpreted" not in prompt


def test_days_lie_inside_checkpoint_periods() -> None:
    periods = [
        RunPeriod(1, date(2024, 1, 1), date(2024, 1, 8)),
        # A week without articles has no checkpoint.
        RunPeriod(2, date(2024, 1, 15), date(2024, 1, 22)),
    ]
    found = list(days(periods, date(2024, 1, 6), date(2024, 1, 16)))
    assert found == [
        (date(2024, 1, 6), 1),
        (date(2024, 1, 7), 1),
        (date(2024, 1, 15), 2),
        (date(2024, 1, 16), 2),
    ]
