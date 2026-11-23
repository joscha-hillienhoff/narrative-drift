"""The known-event files and their schema."""

from datetime import date
from pathlib import Path

import pytest

from narrative_drift.evaluation.events import EventFileError, load_events, parse_events

ROOT = Path(__file__).parent.parent


def test_the_techcrunch_check_set_is_complete_and_referenced() -> None:
    events = load_events(ROOT / "eval" / "events.yaml")
    positives = [e for e in events if not e.negative]
    negatives = [e for e in events if e.negative]
    assert len(positives) >= 15
    assert 1 <= len(negatives) <= 2
    assert all(e.url and e.url.startswith("https://") for e in events)
    assert all(date(2022, 1, 1) <= e.date <= date(2026, 2, 15) for e in events)
    assert events == sorted(events, key=lambda e: (e.date, e.id))
    ids = {e.id for e in events}
    assert {"chatgpt-launch", "gpt-4-launch", "deepseek-shock", "gpt-5-launch"} <= ids


def test_the_demo_check_set_loads() -> None:
    events = load_events(ROOT / "demo" / "events.yaml")
    assert [e.id for e in events if e.negative] == ["halcyra-unchanged"]
    assert all(e.url is None for e in events)


VALID = {"id": "an-event", "date": date(2024, 1, 2), "title": "An event", "terms": ["bread"]}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"id": None}, "id"),
        ({"id": "Not Valid"}, "lower-case words"),
        ({"date": "2024-01-02"}, "unquoted YYYY-MM-DD"),
        ({"terms": []}, "non-empty list"),
        ({"terms": ["Sam Altman"]}, "keyword token"),
        ({"url": "http://example.org"}, "https://"),
        ({"negative": "yes"}, "true or false"),
        ({"colour": "red"}, "unknown fields"),
    ],
)
def test_schema_errors(change: dict, message: str) -> None:
    item = {**VALID, **change}
    item = {k: v for k, v in item.items() if v is not None}
    with pytest.raises(EventFileError, match=message):
        parse_events({"events": [item]})


def test_duplicate_ids_and_missing_keys_are_rejected() -> None:
    with pytest.raises(EventFileError, match="duplicate event ids: an-event"):
        parse_events({"events": [VALID, VALID]})
    with pytest.raises(EventFileError, match="single key"):
        parse_events({"events": [VALID], "extra": 1})
    with pytest.raises(EventFileError, match="lacks title"):
        parse_events({"events": [{k: v for k, v in VALID.items() if k != "title"}]})


def test_invalid_yaml_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "events.yaml"
    path.write_text("events: [unclosed\n")
    with pytest.raises(EventFileError, match="not valid YAML"):
        load_events(path)
