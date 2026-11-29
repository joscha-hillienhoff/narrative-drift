"""Interpretations of user-topic shifts, end to end on the test database.

The shift stream of `test_signals_pipeline` with its topic run `whole` and a user topic on its
bakery theme, whose shifts are interpreted by a stub model. The stub answers every prompt with a
reply that cites each keyword for the first article only, so the grounding check has something
to find, and keeps the prompts it was sent.
"""

# The fixture `stream` is imported from the module that defines it.
# ruff: noqa: F811

import json
import re

import pytest
import sqlalchemy as sa
from synthetic import SHIFT_WORDS
from test_signals_pipeline import SIGNAL_CONFIG, stream  # noqa: F401

from narrative_drift.cli import main
from narrative_drift.llm import providers
from narrative_drift.llm.interpret import run_user_interpretations
from narrative_drift.llm.providers import Completion
from narrative_drift.user_topics import store
from narrative_drift.user_topics.run import UserTopicConfig, run_user_topics

pytestmark = pytest.mark.db

RUN = "whole"
TYPES = ("volume", "drift")


class Analyst:
    """A stub model for the user-topic prompts; `during` runs before each reply."""

    name, model = "ollama", "stub-analyst"

    def __init__(self, during=None) -> None:
        self.prompts: list[tuple[str, str]] = []
        self.during = during

    def complete(self, prompt: str, prompt_version: str) -> Completion:
        self.prompts.append((prompt_version, prompt))
        if self.during:
            self.during()
        ranks = [int(n) for n in re.findall(r"^\[Article (\d+)\]", prompt, re.M)]
        terms = [
            term
            for line in prompt.splitlines()
            if line.startswith("Keywords that ")
            for term in line.split(": ", 1)[1].split(", ")
            if term != "(none)"
        ]
        reply = {
            "article_summaries": [{"rank": r, "summary": f"Invented article {r}."} for r in ranks],
            "term_coverage": [{"term": t, "article_ranks": ranks[:1]} for t in terms],
            "justification": "The articles turn to rockets [Article 1].",
        }
        if prompt_version == "user-drift-v1":
            reply |= {
                "before_summary": "The bakery topic covered bread and ovens.",
                "after_summary": "It now covers rocket launches.",
                "classification": "content_shift",
            }
        else:
            reply |= {
                "baseline_summary": "The bakery topic covers bread.",
                "period_summary": "This period it covers more bread.",
                "classification": "volume_change",
            }
        return Completion(json.dumps(reply), 300, 80, 0.0, 20.0, cache_hit=False)


@pytest.fixture
def bakery(stream: sa.Engine) -> int:
    """The ID of a user topic on the stream's bakery theme, computed in the run."""
    with stream.begin() as conn:
        topic_id = store.create_topic(conn, "Bakery", "An invented bakery.", ["bread", "oven"]).id
    run_user_topics(stream, RUN, UserTopicConfig(), SIGNAL_CONFIG)
    return topic_id


def _rows(engine: sa.Engine, query: str) -> list[sa.Row]:
    with engine.connect() as conn:
        return conn.execute(sa.text(query)).all()


INTERPRETATIONS = (
    "SELECT s.signal_type, i.*, k.purpose, k.prompt_version, k.model "
    "FROM user_topic_shift_interpretations i JOIN user_topic_signals s ON s.id = i.signal_id "
    "JOIN llm_calls k ON k.id = i.llm_call_id ORDER BY s.signal_type, s.id"
)


def _signal_count(engine: sa.Engine) -> int:
    return len(_rows(engine, "SELECT id FROM user_topic_signals"))


def test_the_drift_of_a_user_topic_is_interpreted_and_checked(
    stream: sa.Engine, bakery: int
) -> None:
    analyst = Analyst()
    report = run_user_interpretations(stream, RUN, analyst, TYPES)
    signals = _signal_count(stream)
    assert (report.called, report.stored, report.failed, report.existing) == (
        signals,
        signals,
        0,
        0,
    )

    drift_prompt = next(prompt for version, prompt in analyst.prompts if version == "user-drift-v1")
    assert (
        "Topic followed by the user: Bakery\nIts description: An invented bakery." in drift_prompt
    )
    assert "The user defined it by the keywords bread, oven." in drift_prompt
    assert "Top keywords of its articles before the shift: " in drift_prompt
    after = re.search(r"after the shift: (.*)", drift_prompt).group(1).split(", ")
    assert set(SHIFT_WORDS) & set(after)
    assert "[Article 1]" in drift_prompt

    drift = next(row for row in _rows(stream, INTERPRETATIONS) if row.signal_type == "drift")
    assert (drift.before_summary, drift.after_summary, drift.classification) == (
        "The bakery topic covered bread and ovens.",
        "It now covers rocket launches.",
        "content_shift",
    )
    assert (drift.purpose, drift.prompt_version, drift.model) == (
        "interpret_user_drift",
        "user-drift-v1",
        "stub-analyst",
    )
    # Each keyword is cited for the first article only: wrong wherever another article has it.
    assert drift.coverage_disagreements > 0
    assert 0 <= drift.term_coverage <= 1
    assert {g["term"] for g in drift.grounding} >= set(SHIFT_WORDS) & set(after)
    summaries = _rows(
        stream,
        "SELECT a.summary FROM user_topic_shift_interpretation_articles a "
        f"WHERE a.signal_id = {drift.signal_id}",
    )
    assert summaries and all(row.summary.startswith("Invented article") for row in summaries)

    volumes = [row for row in _rows(stream, INTERPRETATIONS) if row.signal_type == "volume"]
    assert all(row.purpose == "interpret_user_volume" for row in volumes)
    assert all(row.classification == "volume_change" for row in volumes)


def test_interpretations_are_kept_regenerated_or_limited(stream: sa.Engine, bakery: int) -> None:
    assert run_user_interpretations(stream, RUN, Analyst(), TYPES, limit=1).stored == 1
    signals = _signal_count(stream)
    resumed = run_user_interpretations(stream, RUN, Analyst(), TYPES)
    assert (resumed.existing, resumed.stored) == (1, signals - 1)
    again = run_user_interpretations(stream, RUN, Analyst(), TYPES)
    assert (again.existing, again.called) == (signals, 0)

    calls = {row.signal_id: row.llm_call_id for row in _rows(stream, INTERPRETATIONS)}
    regenerated = run_user_interpretations(stream, RUN, Analyst(), ["drift"], regenerate=True)
    assert (regenerated.existing, regenerated.stored) == (0, 1)
    rows = _rows(stream, INTERPRETATIONS)
    assert len(rows) == signals
    changed = [row for row in rows if calls[row.signal_id] != row.llm_call_id]
    assert [row.signal_type for row in changed] == ["drift"]


def test_recomputing_or_changing_a_user_topic_drops_its_interpretations(
    stream: sa.Engine,
    bakery: int,
) -> None:
    run_user_interpretations(stream, RUN, Analyst(), TYPES)
    run_user_topics(stream, RUN, UserTopicConfig(), SIGNAL_CONFIG)
    assert _signal_count(stream) > 0
    assert _rows(stream, INTERPRETATIONS) == []
    assert _rows(stream, "SELECT * FROM user_topic_shift_interpretation_articles") == []

    run_user_interpretations(stream, RUN, Analyst(), TYPES)
    with stream.begin() as conn:
        store.update_topic(conn, bakery, "Bakery", "A changed description.", ["bread", "oven"])
    # The results of the old definition stay until they are recomputed; the interpretations,
    # whose prompts showed the old definition, do not.
    assert _signal_count(stream) > 0
    assert _rows(stream, INTERPRETATIONS) == []
    # Every reply was paid for and stays in the ledger.
    assert len(_rows(stream, "SELECT id FROM llm_calls")) == 2 * _signal_count(stream)


def test_a_reply_for_a_signal_recomputed_meanwhile_is_not_stored(
    stream: sa.Engine,
    bakery: int,
) -> None:
    def recompute() -> None:
        run_user_topics(stream, RUN, UserTopicConfig(), SIGNAL_CONFIG)

    report = run_user_interpretations(stream, RUN, Analyst(during=recompute), ["drift"])
    assert report.called == 1
    assert _rows(stream, INTERPRETATIONS) == []
    assert len(_rows(stream, "SELECT id FROM llm_calls")) == 1


def test_the_cli_interprets_user_topics(
    stream: sa.Engine,
    bakery: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(providers, "make_provider", lambda *args, **kwargs: Analyst())
    caplog.set_level("INFO")
    assert main(["interpret", "--run", RUN, "--user-topics", "--type", "drift"]) == 0
    assert "user-topic interpretations: 1 stored, 0 failed, 0 already present" in caplog.text
    assert [row.signal_type for row in _rows(stream, INTERPRETATIONS)] == ["drift"]
    # Detected topics' interpretations are a separate command.
    assert _rows(stream, "SELECT * FROM shift_interpretations") == []

    caplog.clear()
    assert main(["interpret", "--run", RUN, "--user-topics", "--regenerate"]) == 0
    signals = _signal_count(stream)
    assert f"user-topic interpretations: {signals} stored, 0 failed, 0 already present" in (
        caplog.text
    )

    with pytest.raises(SystemExit) as exit_info:
        main(["interpret", "--run", RUN, "--user-topics", "--type", "birth"])
    assert exit_info.value.code == 2
    assert "user topics have no birth signals" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exit_info:
        main(["interpret", "--run", "missing", "--user-topics"])
    assert exit_info.value.code == 1
    assert "'missing' has no checkpoints" in capsys.readouterr().err
