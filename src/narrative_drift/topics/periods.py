"""Calendar periods in UTC: days, ISO weeks (Monday to Sunday) and months."""

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum


class Period(StrEnum):
    DAY = "day"
    WEEK = "week"
    MONTH = "month"

    def floor(self, day: date) -> date:
        """First day of the period that contains `day`."""
        if self is Period.WEEK:
            return day - timedelta(days=day.weekday())
        if self is Period.MONTH:
            return day.replace(day=1)
        return day

    def next_start(self, start: date) -> date:
        if self is Period.WEEK:
            return start + timedelta(weeks=1)
        if self is Period.MONTH:
            return date(start.year + start.month // 12, start.month % 12 + 1, 1)
        return start + timedelta(days=1)


def to_datetime(day: date) -> datetime:
    """Midnight UTC at the start of `day`."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def periods(period: Period, start: date, until: date) -> Iterator[tuple[date, date]]:
    """Complete periods `[start, end)` from `start` (a period start) that end by `until`.

    `until` is inclusive: a period ending at midnight after `until` is complete.
    """
    end_limit = until + timedelta(days=1)
    while (end := period.next_start(start)) <= end_limit:
        yield start, end
        start = end
