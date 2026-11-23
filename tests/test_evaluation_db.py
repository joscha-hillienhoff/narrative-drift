"""The evaluation on the test database: recall of the injected shift, the report and its files,
and the labelled-sample export read back by the scorer."""

import csv
from datetime import timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from synthetic import SHIFT_WORDS
from test_llm_pipeline import FIXTURES as REPLIES
from test_llm_pipeline import signals  # noqa: F401
from test_signals_pipeline import SHIFT_WEEK, SIGNAL_CONFIG, WEEKS, stream  # noqa: F401

from narrative_drift.cli import main
from narrative_drift.evaluation import labels
from narrative_drift.evaluation.events import Event
from narrative_drift.evaluation.metrics import LagWindow, detect, recall
from narrative_drift.evaluation.report import build_report, load_signals, write_report
from narrative_drift.llm.interpret import run_interpretations
from narrative_drift.llm.labels import run_labels
from narrative_drift.llm.providers import ReplayProvider
from narrative_drift.signals.detect import SIGNAL_TYPES
from narrative_drift.signals.run import run_signals

pytestmark = pytest.mark.db

SHIFT = Event("bakery-shift", SHIFT_WEEK, "The bakery theme shifts", tuple(SHIFT_WORDS), None)
CONTROL = Event("weather-control", SHIFT_WEEK, "Nothing happens", ("umbrella",), None, True)
EVENTS_YAML = f"""events:
  - id: bakery-shift
    date: {SHIFT_WEEK.isoformat()}
    title: The bakery theme shifts
    terms: [{", ".join(SHIFT_WORDS)}]
"""


@pytest.fixture
def detected(stream: sa.Engine) -> sa.Engine:  # noqa: F811
    run_signals(stream, "whole", SIGNAL_CONFIG)
    return stream


def test_recall_finds_the_injected_shift_at_the_edge_of_the_lag_window(
    detected: sa.Engine,
) -> None:
    with detected.connect() as conn:
        signals = load_signals(conn, "whole")
    (drift,) = [s for s in signals if s.signal_type == "drift"]
    assert set(SHIFT_WORDS) & drift.terms
    lag = (drift.period_start - SHIFT_WEEK).days
    assert 0 <= lag <= 21

    def recall_at(window: LagWindow) -> dict[str, float | None]:
        return {t: r.value for t, r in recall(detect([SHIFT, CONTROL], signals, window)).items()}

    # The window must reach the onset period: up to its first day, not a day short of it.
    assert recall_at(LagWindow(0, lag))["drift"] == 1.0
    if lag:
        assert recall_at(LagWindow(0, lag - 1))["drift"] == 0.0
    # Births happen in the first week only, long before the shift.
    assert recall_at(LagWindow(0, lag))["birth"] == 0.0
    assert recall_at(LagWindow(lag + 7, lag + 14))["drift"] == 0.0


def test_eval_report_writes_markdown_and_figures(
    detected: sa.Engine, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    events = tmp_path / "events.yaml"
    events.write_text(EVENTS_YAML)
    out = tmp_path / "report"
    caplog.set_level("INFO")
    args = ["eval", "report", "--run", "whole", "--events", str(events), "--out", str(out)]
    args += ["--lag-max", "21", "--labels", str(tmp_path / "labels")]
    assert main(args) == 0
    assert f"wrote {out / 'report.md'}" in caplog.text

    report = (out / "report.md").read_text()
    assert "| periods | 30 weeks, " in report
    assert "| drift | 1 of 1 | 100% |" in report
    assert "| birth | 2 | " in report  # signal rates: two births in the first week
    assert "Pending: no judgements" in report
    assert {p.name for p in (out / "figures").iterdir()} == {
        "recall_by_lag.png",
        "cluster_quality.png",
    }
    # The same run gives the same report.
    assert main(args) == 0
    assert (out / "report.md").read_text() == report


def test_eval_report_rejects_a_missing_events_file(
    detected: sa.Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["eval", "report", "--run", "whole", "--events", str(tmp_path / "none.yaml")])
    assert exit_info.value.code == 1
    assert "none.yaml does not exist" in capsys.readouterr().err


def test_report_signal_rates_use_active_topic_months(detected: sa.Engine, tmp_path: Path) -> None:
    report = build_report(detected, "whole", [SHIFT], "events.yaml", LagWindow(0, 21), tmp_path)
    # Two topics, active in each of the 30 weekly periods.
    assert report.topic_months == pytest.approx(2 * WEEKS * 7 / 30.4375)
    total = sum(report.rates[t][0] for t in SIGNAL_TYPES)
    assert report.rates["any"] == (total, pytest.approx(total / report.topic_months))
    assert len(report.quality) == WEEKS
    assert len(report.coherence) == 2 and all(c is not None for c in report.coherence)


def test_sample_export_and_scoring_round_trip(
    signals: sa.Engine,  # noqa: F811
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    replay = ReplayProvider("hand-written", REPLIES)
    run_labels(signals, "whole", replay)
    run_interpretations(signals, "whole", replay, SIGNAL_TYPES)
    out = tmp_path / "labels"
    caplog.set_level("INFO")
    assert main(["eval", "sample", "--run", "whole", "--out", str(out), "--shifts", "4"]) == 0

    with (out / labels.SHIFTS_FILE).open() as file:
        shifts = list(csv.DictReader(file))
    with (out / labels.TOPIC_LABELS_FILE).open() as file:
        topic_labels = list(csv.DictReader(file))
    assert f"wrote {len(shifts)} shifts and {len(topic_labels)} topic labels" in caplog.text
    # Births at the run's start are left out.
    types = [row["signal_type"] for row in shifts]
    assert "drift" in types and "birth" not in types
    drift = types.index("drift")
    assert shifts[drift]["article_urls"].startswith("https://news.example/shift/")
    assert len(shifts[drift]["article_urls"].split()) == labels.ARTICLES_PER_ROW
    assert topic_labels and all(row["label"] for row in topic_labels)
    assert all(row["judgement"] == "" for row in shifts + topic_labels)
    assert labels.score_shifts(out / labels.SHIFTS_FILE).pending

    # Existing files may hold judgements: they are not replaced without --overwrite.
    with pytest.raises(SystemExit):
        main(["eval", "sample", "--run", "whole", "--out", str(out)])

    shifts[drift]["judgement"] = "content_shift"
    with (out / labels.SHIFTS_FILE).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=labels.SHIFT_COLUMNS)
        writer.writeheader()
        writer.writerows(shifts)
    report = build_report(signals, "whole", [SHIFT], "events.yaml", LagWindow(0, 21), out)
    assert report.shifts is not None and report.shifts.judged == 1
    with signals.connect() as conn:
        call = conn.execute(
            sa.text(
                "SELECT classification FROM shift_interpretations "
                "JOIN shift_signals s ON s.id = signal_id WHERE s.signal_type = 'drift'"
            )
        ).scalar_one()
    assert report.classification_agreement == (int(call == "content_shift"), 1)
    write_report(report, tmp_path / "report")
    text = (tmp_path / "report" / "report.md").read_text()
    assert f"1 of {len(shifts)} sampled shifts judged." in text
    assert "| drift | 0 | 1 | 0 | 100% |" in text


def test_sample_export_of_an_unknown_run_fails(
    detected: sa.Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["eval", "sample", "--run", "missing", "--out", str(tmp_path)])
    assert "has no signals or topic labels" in capsys.readouterr().err
    assert not (tmp_path / labels.SHIFTS_FILE).exists()


def test_signals_are_loaded_with_onset_period_bounds(detected: sa.Engine) -> None:
    with detected.connect() as conn:
        signals = load_signals(conn, "whole")
    assert signals and all(s.period_end - s.period_start == timedelta(weeks=1) for s in signals)
