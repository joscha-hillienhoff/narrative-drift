"""Scoring a filled labelled sample, from the small invented files in `fixtures/labels`."""

from collections import Counter
from pathlib import Path

import pytest

from narrative_drift.cli import main
from narrative_drift.evaluation.labels import (
    SampleError,
    format_scores,
    precision,
    score_shifts,
    score_topic_labels,
)

FIXTURES = Path(__file__).parent / "fixtures" / "labels"


def test_score_shifts_counts_judgements_per_signal_type() -> None:
    score = score_shifts(FIXTURES / "shifts.csv")
    assert score is not None
    assert (score.rows, score.judged, score.pending) == (6, 5, False)
    assert score.counts["drift"] == Counter(narrative_shift=1, content_shift=1)
    assert score.counts["birth"] == Counter(content_shift=1, noise=1)
    assert "death" not in score.counts  # its only row is not judged yet
    assert score.judgements == {
        3: "content_shift",
        8: "noise",
        15: "narrative_shift",
        16: "content_shift",
        21: "noise",
    }
    assert precision(score.counts["birth"]) == 0.5
    assert precision(Counter()) is None


def test_score_topic_labels() -> None:
    score = score_topic_labels(FIXTURES / "topic_labels.csv")
    assert score is not None
    assert (score.rows, score.judged) == (3, 2)
    assert score.counts["all"] == Counter(accurate=1, vague=1)


def test_missing_files_and_an_empty_sample(tmp_path: Path) -> None:
    assert score_shifts(tmp_path / "shifts.csv") is None
    empty = tmp_path / "shifts.csv"
    empty.write_text((FIXTURES / "shifts.csv").read_text().splitlines()[0] + "\n")
    score = score_shifts(empty)
    assert score is not None and score.pending


def test_an_unknown_judgement_is_rejected_with_its_line(tmp_path: Path) -> None:
    path = tmp_path / "shifts.csv"
    path.write_text((FIXTURES / "shifts.csv").read_text().replace("noise,split", "maybe,split"))
    with pytest.raises(SampleError, match=r"line 3: judgement 'maybe'"):
        score_shifts(path)


def test_eval_score_prints_a_summary(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NARRATIVE_DRIFT_DATABASE_URL", "postgresql+psycopg://unused/unused")
    assert main(["eval", "score", "--labels", str(FIXTURES)]) == 0
    out = capsys.readouterr().out
    shifts, topic_labels = (
        score_shifts(FIXTURES / "shifts.csv"),
        score_topic_labels(FIXTURES / "topic_labels.csv"),
    )
    assert out == format_scores(shifts, topic_labels) + "\n"
    assert "shifts: 5 of 6 judged" in out
    assert "drift: 1 narrative_shift, 1 content_shift, 0 noise; real shifts 100%" in out
    assert "topic labels: 2 of 3 judged" in out
