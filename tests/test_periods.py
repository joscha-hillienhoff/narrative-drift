from datetime import date

import pytest

from narrative_drift.topics.periods import Period, periods


@pytest.mark.parametrize(
    ("period", "day", "start"),
    [
        (Period.DAY, date(2024, 3, 6), date(2024, 3, 6)),
        (Period.WEEK, date(2024, 3, 6), date(2024, 3, 4)),  # a Wednesday; weeks start on Monday
        (Period.WEEK, date(2024, 3, 4), date(2024, 3, 4)),
        (Period.MONTH, date(2024, 12, 31), date(2024, 12, 1)),
    ],
)
def test_floor(period: Period, day: date, start: date) -> None:
    assert period.floor(day) == start


def test_month_rolls_over_the_year() -> None:
    assert Period.MONTH.next_start(date(2024, 12, 1)) == date(2025, 1, 1)


def test_only_complete_periods_up_to_the_inclusive_until() -> None:
    weeks = list(periods(Period.WEEK, date(2024, 3, 4), date(2024, 3, 17)))
    assert weeks == [
        (date(2024, 3, 4), date(2024, 3, 11)),
        (date(2024, 3, 11), date(2024, 3, 18)),
    ]
    # One day short of the second week's end: that week is incomplete.
    assert len(list(periods(Period.WEEK, date(2024, 3, 4), date(2024, 3, 16)))) == 1
    assert list(periods(Period.MONTH, date(2024, 1, 1), date(2024, 1, 30))) == []
