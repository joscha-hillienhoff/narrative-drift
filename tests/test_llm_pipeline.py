"""Labels and interpretations of the shift stream, end to end on the test database.

The replies are hand-written replay files in `fixtures/llm`, keyed by the prompts this stream
produces. They describe the invented stream as a model might; the drift and volume replies
contain deliberate citation errors (one and three) so that the grounding check has something to
find.
"""

import socket
from pathlib import Path

import pytest
import sqlalchemy as sa
from synthetic import SHIFT_WORDS
from test_signals_pipeline import SHIFT_WEEK, SIGNAL_CONFIG, stream  # noqa: F401

from narrative_drift.cli import main
from narrative_drift.llm.calls import CallReport
from narrative_drift.llm.interpret import InterpretConfig, run_interpretations
from narrative_drift.llm.labels import LabelConfig, run_labels
from narrative_drift.llm.providers import Completion, ReplayProvider
from narrative_drift.signals.run import run_signals

pytestmark = pytest.mark.db

FIXTURES = Path(__file__).parent / "fixtures" / "llm"


@pytest.fixture
def signals(stream: sa.Engine, monkeypatch: pytest.MonkeyPatch) -> sa.Engine:  # noqa: F811
    """The shift stream's topic run `whole` with its signals, and the committed replies."""
    run_signals(stream, "whole", SIGNAL_CONFIG)
    monkeypatch.setenv("NARRATIVE_DRIFT_LLM_REPLAY_DIR", str(FIXTURES))
    return stream


def _replay() -> ReplayProvider:
    return ReplayProvider("hand-written", FIXTURES)


def _rows(engine: sa.Engine, query: str) -> list[sa.Row]:
    with engine.connect() as conn:
        return conn.execute(sa.text(query)).all()


LABELS = (
    "SELECT c.period_start, l.topic_id, l.label, l.description, l.keywords, "
    "k.provider, k.model, k.prompt_version, k.cost_usd, k.cache_hit "
    "FROM topic_labels l JOIN topic_checkpoints c ON c.id = l.checkpoint_id "
    "JOIN llm_calls k ON k.id = l.llm_call_id ORDER BY c.period_start, l.topic_id"
)
INTERPRETATIONS = (
    "SELECT s.signal_type, i.*, k.purpose, k.prompt_version, k.cost_usd "
    "FROM shift_interpretations i JOIN shift_signals s ON s.id = i.signal_id "
    "JOIN llm_calls k ON k.id = i.llm_call_id ORDER BY s.signal_type"
)


def test_label_labels_each_topic_once_and_is_idempotent(
    signals: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    assert main(["label", "--run", "whole"]) == 0
    assert "provider replay, model hand-written" in caplog.text
    assert "labels: 2 stored, 0 failed" in caplog.text
    labels = _rows(signals, LABELS)
    assert [row.label for row in labels] == ["Bakeries and bread", "Rain and umbrellas"]
    for row in labels:
        assert row.period_start == labels[0].period_start
        assert "market" in row.keywords
        assert (row.provider, row.model, row.prompt_version) == (
            "replay",
            "hand-written",
            "label-v1",
        )
        assert row.cost_usd == 0
        assert row.cache_hit

    caplog.clear()
    assert main(["label", "--run", "whole"]) == 0
    assert "labels: 0 stored, 0 failed, 2 already present" in caplog.text
    assert _rows(signals, LABELS) == labels
    assert len(_rows(signals, "SELECT id FROM llm_calls")) == 2


def test_a_topic_is_labelled_again_once_its_keywords_move(signals: sa.Engine) -> None:
    report = run_labels(signals, "whole", _replay(), LabelConfig(relabel_overlap=0.7))
    assert report.stored == 3
    bakery = [row for row in _rows(signals, LABELS) if row.label.startswith("Bakeries")]
    assert [row.label for row in bakery] == ["Bakeries and bread", "Bakeries turn to rockets"]
    assert bakery[1].period_start.date() >= SHIFT_WEEK
    assert set(SHIFT_WORDS) <= set(bakery[1].keywords)


def test_label_limit_and_resume(signals: sa.Engine) -> None:
    assert run_labels(signals, "whole", _replay(), limit=1).stored == 1
    resumed = run_labels(signals, "whole", _replay())
    assert (resumed.existing, resumed.stored) == (1, 1)
    assert len(_rows(signals, LABELS)) == 2


def test_interpret_explains_the_shift_and_checks_its_grounding(
    signals: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    assert main(["label", "--run", "whole"]) == 0
    caplog.set_level("INFO")
    assert main(["interpret", "--run", "whole"]) == 0
    # Both births fall into the run's first weeks, where every topic is new.
    assert "interpretations: 2 stored, 0 failed, 0 already present, 2 not eligible" in caplog.text

    drift, volume = _rows(signals, INTERPRETATIONS)
    assert drift.signal_type == "drift"
    assert drift.classification == "content_shift"
    assert "rocket" in drift.after_summary
    assert (drift.purpose, drift.prompt_version) == ("interpret_drift", "drift-v1")
    # Nine cited terms, one of them (crust) in no article; one wrong (term, article) claim.
    assert drift.term_coverage == pytest.approx(8 / 9)
    assert drift.coverage_disagreements == 1
    assert drift.low_grounding is False
    crust = next(t for t in drift.grounding if t["term"] == "crust")
    assert len(crust["cited_in"]) == 1 and crust["found_in"] == []

    assert volume.signal_type == "volume"
    assert volume.classification == "content_shift"
    assert volume.before_summary and volume.after_summary and volume.summary is None
    assert volume.term_coverage == pytest.approx(6 / 9)
    assert volume.coverage_disagreements == 3
    assert volume.low_grounding is True

    summaries = _rows(
        signals,
        "SELECT sa.rank, i.summary FROM shift_interpretation_articles i "
        "JOIN shift_signals s ON s.id = i.signal_id AND s.signal_type = 'drift' "
        "JOIN shift_signal_articles sa ON sa.signal_id = i.signal_id "
        "AND sa.article_id = i.article_id ORDER BY sa.rank",
    )
    assert [row.rank for row in summaries] == [1, 2, 3, 4, 5]
    assert summaries[4].summary == "A rocket launch carrying satellites."

    caplog.clear()
    assert main(["interpret", "--run", "whole"]) == 0
    assert "interpretations: 0 stored, 0 failed, 2 already present, 2 not eligible" in caplog.text


def test_interpret_by_type_and_births_after_the_buffer(signals: sa.Engine) -> None:
    assert main(["label", "--run", "whole"]) == 0
    assert main(["interpret", "--run", "whole", "--type", "drift"]) == 0
    assert [row.signal_type for row in _rows(signals, INTERPRETATIONS)] == ["drift"]

    report = run_interpretations(
        signals, "whole", _replay(), ["birth"], InterpretConfig(birth_buffer_days=-1)
    )
    assert report.stored == 2
    births = [row for row in _rows(signals, INTERPRETATIONS) if row.signal_type == "birth"]
    assert all(row.term_coverage == 1.0 and row.coverage_disagreements == 0 for row in births)
    assert all(row.summary and row.classification is None for row in births)


def test_missing_and_unusable_replies_are_counted(signals: sa.Engine, tmp_path: Path) -> None:
    report = run_labels(signals, "whole", ReplayProvider("hand-written", tmp_path))
    assert report == CallReport(called=2, failed=2)
    # Nothing was answered, so nothing reaches the ledger.
    assert _rows(signals, "SELECT id FROM llm_calls") == []

    class Rambling:
        name, model = "ollama", "rambling-model"

        def complete(self, prompt: str, prompt_version: str) -> Completion:
            return Completion("I think it is about bread.", 50, 8, 0.0, 120.0, cache_hit=False)

    report = run_labels(signals, "whole", Rambling())
    assert (report.called, report.failed, report.stored) == (2, 2, 0)
    calls = _rows(signals, "SELECT provider, model, input_tokens, latency_ms FROM llm_calls")
    assert calls == [("ollama", "rambling-model", 50, 120.0)] * 2
    assert _rows(signals, LABELS) == []


def test_llm_costs_prints_the_ledger(
    signals: sa.Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["label", "--run", "whole"]) == 0
    assert main(["interpret", "--run", "whole"]) == 0
    with signals.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO llm_calls (provider, model, prompt_version, purpose, input_tokens, "
                "output_tokens, cost_usd, latency_ms, cache_hit) VALUES "
                "('openrouter', 'vendor/model', 'label-v1', 'topic_label', 400, 60, 0.0015, 900, "
                "false), ('openrouter', 'vendor/model', 'label-v1', 'topic_label', 300, 50, NULL, "
                "700, false)"
            )
        )
    capsys.readouterr()
    assert main(["llm", "costs"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == [
        "provider",
        "model",
        "purpose",
        "calls",
        "cached",
        "in",
        "out",
        "usd",
        "ms",
    ]
    rows = {tuple(line.split()[:3]): line.split()[3:] for line in lines[1:-1]}
    assert rows[("openrouter", "vendor/model", "topic_label")] == [
        "2", "0", "700", "110", "0.001500", "(+1", "unpriced)", "800",
    ]  # fmt: skip
    assert rows[("replay", "hand-written", "topic_label")][:2] == ["2", "2"]
    assert rows[("replay", "hand-written", "interpret_drift")][4] == "0.000000"
    total = lines[-1].split()
    assert total[:3] == ["total", "6", "4"]


def test_unknown_runs_are_reported(signals: sa.Engine, capsys: pytest.CaptureFixture[str]) -> None:
    for command in ("label", "interpret"):
        with pytest.raises(SystemExit) as exit_info:
            main([command, "--run", "missing"])
        assert exit_info.value.code == 1
        assert "'missing' has no checkpoints" in capsys.readouterr().err


def test_an_unreachable_ollama_stops_the_run(
    signals: sa.Engine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("NARRATIVE_DRIFT_OLLAMA_URL", f"http://127.0.0.1:{port}")
    with pytest.raises(SystemExit) as exit_info:
        main(["label", "--run", "whole", "--provider", "ollama"])
    assert exit_info.value.code == 1
    assert "cannot reach" in capsys.readouterr().err
    assert _rows(signals, "SELECT id FROM llm_calls") == []
