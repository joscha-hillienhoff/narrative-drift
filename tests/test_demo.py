"""The demo path end to end on the test database: the committed synthetic corpus through every
pipeline step with its recorded replies, then the evaluation against its injected events."""

from datetime import date
from pathlib import Path

import pytest
import sqlalchemy as sa

from narrative_drift.cli import main
from narrative_drift.demo import RUN_NAME
from narrative_drift.evaluation.events import load_events
from narrative_drift.evaluation.metrics import LagWindow
from narrative_drift.evaluation.report import build_report

pytestmark = pytest.mark.db

DEMO = Path(__file__).parent.parent / "demo"


def _user_shifts(engine: sa.Engine) -> list[tuple[str, str, date]]:
    with engine.connect() as conn:
        rows = conn.execute(
            sa.text(
                "SELECT t.name, s.signal_type, c.period_start FROM user_topic_signals s "
                "JOIN user_topics t ON t.id = s.user_topic_id "
                "JOIN topic_checkpoints c ON c.id = s.checkpoint_id ORDER BY 1, 3, 2"
            )
        ).all()
    return [(name, kind, start.date()) for name, kind, start in rows]


def test_demo_runs_offline_and_finds_the_injected_events(
    engine: sa.Engine,
    test_database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", test_database_url)
    caplog.set_level("INFO")
    assert main(["demo", "--fixture", str(DEMO)]) == 0
    assert "corpus: 4025 articles, 4025 newly inserted" in caplog.text
    assert "topics: 65 periods processed" in caplog.text
    # Every prompt of the demo has a recorded reply.
    assert "labels: 134 stored, 0 failed" in caplog.text
    assert "interpretations: 96 stored, 0 failed" in caplog.text
    assert "user-topic interpretations: 16 stored, 0 failed" in caplog.text
    assert "briefings 2024-11-18 to 2024-11-24: 7 stored, 0 failed" in caplog.text
    assert "briefings 2025-03-24 to 2025-03-30: 7 stored, 0 failed" in caplog.text
    with engine.connect() as conn:
        flagged = conn.execute(
            sa.text("SELECT count(*) FROM daily_briefings WHERE low_grounding")
        ).scalar_one()
    assert flagged == 0
    assert "user topics: 2 added, 2 computed" in caplog.text
    user_shifts = _user_shifts(engine)

    # A second run finds nothing left to do, and recomputes the user topics to the same shifts.
    caplog.clear()
    assert main(["demo", "--fixture", str(DEMO)]) == 0
    assert "4025 articles, 0 newly inserted" in caplog.text
    assert "topics: 0 periods processed" in caplog.text
    assert "labels: 0 stored, 0 failed" in caplog.text
    assert "briefings 2025-03-24 to 2025-03-30: 0 stored, 0 failed" in caplog.text
    assert "user topics: 0 added, 2 computed" in caplog.text
    assert _user_shifts(engine) == user_shifts
    # Recomputing the user topics dropped their interpretations, requested again from replay.
    assert "user-topic interpretations: 16 stored, 0 failed" in caplog.text

    # The daily update continues the demo run from its saved state; the corpus has no later days.
    monkeypatch.setenv("NARRATIVE_DRIFT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("NARRATIVE_DRIFT_LLM_REPLAY_DIR", str(DEMO / "llm-replay"))
    caplog.clear()
    update = ["update", "--run", RUN_NAME, "--label", "--interpret", "--briefing"]
    assert main([*update, "--provider", "replay", "--model", "demo-fixture"]) == 0
    assert "topics: 0 new periods" in caplog.text
    assert "user topics: 0 recomputed" in caplog.text
    assert "label: 0 stored, 0 failed, 134 already present" in caplog.text
    assert "interpret user topics: 0 stored, 0 failed, 16 already present" in caplog.text
    assert "briefing: 0 stored, 0 failed, 0 already present" in caplog.text
    assert f"run {RUN_NAME!r} is processed up to 2025-03-30" in caplog.text

    # The example user topics show the recall burst and the turn of coverage to lawsuits.
    assert ("Battery safety", "volume", date(2024, 9, 23)) in user_shifts
    assert ("Lumora Labs", "drift", date(2024, 10, 14)) in user_shifts

    events = load_events(DEMO / "events.yaml")
    report = build_report(engine, RUN_NAME, events, "events.yaml", LagWindow(0, 7), tmp_path)
    found = {d.event.id for d in report.detections if d.signals}
    assert found == {
        "voltaric-recall",
        "lumora-scrutiny",
        "qubitarc-appears",
        "corvexa-collapse",
        "sentigrid-outage",
    }
    assert report.recall["birth"].detected == 5
    assert all(g.interpreted for g in report.grounding)
