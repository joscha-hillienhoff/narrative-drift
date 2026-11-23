"""Evaluation metrics on plain records: matching, lag-window edges, recall, rates, coherence."""

from datetime import date, timedelta

import pytest

from narrative_drift.evaluation.events import Event
from narrative_drift.evaluation.metrics import (
    ANY,
    LagWindow,
    SignalRecord,
    detect,
    in_window,
    keyword_coherence,
    npmi,
    recall,
    recall_by_lag,
    signal_rates,
    term_matches,
    topic_months,
)

EVENT_DAY = date(2024, 3, 13)  # a Wednesday
WEEK = timedelta(weeks=1)


def week_of(day: date) -> date:
    return day - timedelta(days=day.weekday())


def signal(
    start: date, signal_type: str = "drift", terms: tuple[str, ...] = ("bakery",), n: int = 1
) -> SignalRecord:
    return SignalRecord(n, signal_type, n, start, start + WEEK, frozenset(terms))


def event(terms: tuple[str, ...] = ("bakery",), negative: bool = False, id: str = "e") -> Event:
    return Event(id, EVENT_DAY, "An invented event", terms, None, negative)


def test_terms_match_whole_keywords_or_parts_of_joined_names() -> None:
    assert term_matches(["altman"], ["sam_altman", "board"])
    assert term_matches(["sam_altman"], ["sam_altman"])
    assert not term_matches(["alt"], ["sam_altman", "altitude"])
    assert not term_matches(["bakery"], [])


@pytest.mark.parametrize(
    ("start", "window", "expected"),
    [
        # The period holding the event overlaps a window starting on the event's day.
        (week_of(EVENT_DAY), LagWindow(0, 7), True),
        # The period before ends (exclusive) on that Monday, before the event.
        (week_of(EVENT_DAY) - WEEK, LagWindow(0, 7), False),
        # A period starting on the window's last day is still in it, one day later is not.
        (EVENT_DAY + timedelta(days=7), LagWindow(0, 7), True),
        (EVENT_DAY + timedelta(days=8), LagWindow(0, 7), False),
        # A window starting later leaves out the event's own week (Monday 11 to Sunday 17).
        (week_of(EVENT_DAY), LagWindow(5, 7), False),
        (week_of(EVENT_DAY), LagWindow(4, 7), True),
        # Negative lags reach back to signals before the event.
        (week_of(EVENT_DAY) - WEEK, LagWindow(-7, 0), True),
    ],
)
def test_lag_window_edges(start: date, window: LagWindow, expected: bool) -> None:
    assert in_window(EVENT_DAY, signal(start), window) is expected


def test_lag_window_rejects_an_inverted_range() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        LagWindow(3, 2)


def test_recall_counts_detections_per_type_and_leaves_out_negative_events() -> None:
    events = [
        event(("bakery",), id="bakery-shift"),
        event(("umbrella",), id="umbrella-shift"),
        event(("garden",), negative=True, id="garden-control"),
    ]
    signals = [
        signal(week_of(EVENT_DAY), "drift", ("bakery", "oven"), n=1),
        signal(week_of(EVENT_DAY) + WEEK, "volume", ("bakery",), n=2),
        signal(week_of(EVENT_DAY), "birth", ("garden",), n=3),
        # Right terms, but three weeks too late.
        signal(week_of(EVENT_DAY) + 3 * WEEK, "drift", ("umbrella",), n=4),
    ]
    detections = detect(events, signals, LagWindow(0, 7))
    assert [s.id for s in detections[0].signals] == [1, 2]
    assert detections[1].signals == ()
    assert [s.id for s in detections[2].signals] == [3]

    result = recall(detections)
    assert (result["drift"].detected, result["drift"].total) == (1, 2)
    assert result["volume"].value == 0.5
    assert result["birth"].value == 0.0  # the garden birth matches a negative event only
    assert result["death"].value == 0.0
    assert result[ANY].value == 0.5


def test_recall_by_lag_grows_as_the_window_widens() -> None:
    late = signal(week_of(EVENT_DAY) + 3 * WEEK)
    curves = recall_by_lag([event()], [late], 0, [0, 7, 14, 21, 28])
    # Monday three weeks on is 19 days after the Wednesday event.
    assert curves["drift"] == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert curves[ANY] == curves["drift"]
    assert recall_by_lag([], [late], 0, [7])["drift"] == [None]


def test_signal_rates_are_per_topic_month() -> None:
    # Three topics tracked for 61 weekly periods in all: 61 * 7 / 30.4375 = 14.03 months.
    months = topic_months([7] * 61)
    assert months == pytest.approx(61 * 7 / 30.4375)
    signals = [signal(EVENT_DAY, "birth"), signal(EVENT_DAY, "birth"), signal(EVENT_DAY, "drift")]
    rates = signal_rates(signals, months)
    assert rates["birth"] == (2, pytest.approx(2 / months))
    assert rates["drift"][0] == 1
    assert rates["volume"] == (0, 0.0)
    assert rates[ANY] == (3, pytest.approx(3 / months))
    assert signal_rates(signals, 0.0)[ANY] == (3, None)


def test_npmi_bounds() -> None:
    assert npmi(0, 3, 3, 10) == -1.0
    assert npmi(4, 4, 4, 8) == pytest.approx(1.0)  # always together
    assert npmi(2, 4, 4, 8) == pytest.approx(0.0)  # independent
    assert npmi(5, 5, 5, 5) == 1.0


def test_keyword_coherence_averages_pairs_and_skips_unknown_terms() -> None:
    documents = [{"bread", "oven"}, {"bread", "oven"}, {"rain", "cloud"}, {"rain", "cloud"}]
    scores = keyword_coherence(
        [["bread", "oven"], ["bread", "rain"], ["bread", "missing"], ["oven"]], documents
    )
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == -1.0
    assert scores[2] is None  # one known term only
    assert scores[3] is None
