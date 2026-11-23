"""Known events: the check set that signals are evaluated against, read from a YAML file.

Each event is a dated, publicly documented happening with terms that identify the topics
covering it, and a public reference URL. A *negative* event is one the method is not expected to
detect as a shift (a gradual or long-announced change, or news outside the corpus's subject);
it is reported on its own and left out of recall.

    events:
      - id: chatgpt-launch
        date: 2022-11-30
        title: OpenAI releases ChatGPT
        terms: [chatgpt, openai]
        url: https://openai.com/index/chatgpt/   # optional only for invented events
        negative: false        # optional, default false
        note: ...              # optional
"""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_TERM = re.compile(r"^[a-z0-9]+(?:[_-][a-z0-9]+)*$")
_FIELDS = {"id", "date", "title", "terms", "url", "negative", "note"}
_REQUIRED = {"id", "date", "title", "terms"}


class EventFileError(ValueError):
    """The events file does not follow the schema."""


@dataclass(frozen=True)
class Event:
    id: str
    date: date
    title: str
    terms: tuple[str, ...]
    """Keyword tokens (lower case, multi-word names joined by `_`) of topics covering it."""
    url: str | None
    """Public reference: the primary announcement or an encyclopedia article. Only an invented
    event, such as one injected into a synthetic corpus, has none."""
    negative: bool = False
    note: str | None = None


def _event(index: int, item: Any) -> Event:
    where = f"event {index + 1}"
    if not isinstance(item, dict):
        raise EventFileError(f"{where} is not a mapping")
    if missing := _REQUIRED - item.keys():
        raise EventFileError(f"{where} lacks {', '.join(sorted(missing))}")
    if unknown := item.keys() - _FIELDS:
        raise EventFileError(f"{where} has unknown fields {', '.join(sorted(unknown))}")
    event_id = item["id"]
    if not isinstance(event_id, str) or not _ID.match(event_id):
        raise EventFileError(f"{where}: id {event_id!r} is not lower-case words joined by '-'")
    where = f"event {event_id!r}"
    # YAML reads an unquoted ISO date as a date; a datetime is a date subclass and not wanted.
    if type(item["date"]) is not date:
        raise EventFileError(f"{where}: date must be an unquoted YYYY-MM-DD date")
    if not isinstance(item["title"], str) or not item["title"].strip():
        raise EventFileError(f"{where}: title must be a non-empty string")
    terms = item["terms"]
    if not isinstance(terms, list) or not terms:
        raise EventFileError(f"{where}: terms must be a non-empty list")
    for term in terms:
        if not isinstance(term, str) or not _TERM.match(term):
            raise EventFileError(f"{where}: term {term!r} is not a lower-case keyword token")
    url = item.get("url")
    if url is not None and (not isinstance(url, str) or not url.startswith("https://")):
        raise EventFileError(f"{where}: url must be an https:// URL")
    negative = item.get("negative", False)
    if not isinstance(negative, bool):
        raise EventFileError(f"{where}: negative must be true or false")
    note = item.get("note")
    if note is not None and not isinstance(note, str):
        raise EventFileError(f"{where}: note must be a string")
    return Event(event_id, item["date"], item["title"].strip(), tuple(terms), url, negative, note)


def parse_events(data: Any) -> list[Event]:
    if not isinstance(data, dict) or set(data) != {"events"}:
        raise EventFileError("the file must hold a single key, `events`")
    if not isinstance(data["events"], list) or not data["events"]:
        raise EventFileError("`events` must be a non-empty list")
    events = [_event(i, item) for i, item in enumerate(data["events"])]
    ids = [event.id for event in events]
    if duplicates := sorted({i for i in ids if ids.count(i) > 1}):
        raise EventFileError(f"duplicate event ids: {', '.join(duplicates)}")
    return sorted(events, key=lambda event: (event.date, event.id))


def load_events(path: Path) -> list[Event]:
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as error:
        raise EventFileError(f"{path} is not valid YAML: {error}") from error
    return parse_events(data)
