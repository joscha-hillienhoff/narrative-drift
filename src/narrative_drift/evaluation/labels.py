"""A labelled sample: flagged shifts and topic labels judged by a person.

`export_sample` draws a seeded random sample of a run's signals (an equal share per signal type)
and of its topic labels, and writes two CSV templates with IDs, dates, URLs and an empty
judgement column. A person fills in the column, reading each shift or topic in the web UI; the
files hold no article text. `score_sample` reads the filled files back.

Shift judgements: `narrative_shift` (the same subject framed differently), `content_shift` (a
new event or subject) or `noise` (no real change). Topic-label judgements: `accurate`, `vague`
or `wrong`. A row left empty is not judged yet.
"""

import csv
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import sqlalchemy as sa

from narrative_drift.llm.interpret import InterpretConfig
from narrative_drift.signals.detect import BIRTH, SIGNAL_TYPES

SHIFTS_FILE = "shifts.csv"
TOPIC_LABELS_FILE = "topic_labels.csv"
SHIFT_JUDGEMENTS = ("narrative_shift", "content_shift", "noise")
LABEL_JUDGEMENTS = ("accurate", "vague", "wrong")
SHIFT_COLUMNS = (
    "signal_id",
    "signal_type",
    "topic_id",
    "onset",
    "article_urls",
    "judgement",
    "notes",
)
LABEL_COLUMNS = (
    "checkpoint_id",
    "topic_id",
    "period_start",
    "label",
    "article_urls",
    "judgement",
    "notes",
)
ARTICLES_PER_ROW = 3


class SampleError(ValueError):
    """A sample file cannot be written or read as requested."""


def _sample(rows: Sequence[sa.Row], size: int, rng: random.Random) -> list[sa.Row]:
    return rng.sample(list(rows), min(size, len(rows)))


def _shift_rows(conn: sa.Connection, run_name: str, size: int, rng: random.Random) -> list[dict]:
    first = conn.execute(
        sa.text("SELECT min(period_start) FROM topic_checkpoints WHERE run_name = :run"),
        {"run": run_name},
    ).scalar_one()
    signals = conn.execute(
        sa.text(
            "SELECT s.id, s.signal_type, s.topic_id, c.period_start FROM shift_signals s "
            "JOIN topic_checkpoints c ON c.id = s.checkpoint_id WHERE c.run_name = :run "
            "ORDER BY s.id"
        ),
        {"run": run_name},
    ).all()
    # Births at the start of a run are artefacts of the cold start; interpretation skips them too.
    buffer = timedelta(days=InterpretConfig().birth_buffer_days)
    signals = [s for s in signals if s.signal_type != BIRTH or s.period_start - first > buffer]
    per_type = {t: [s for s in signals if s.signal_type == t] for t in SIGNAL_TYPES}
    share, extra = divmod(size, len(SIGNAL_TYPES))
    chosen = []
    for i, signal_type in enumerate(SIGNAL_TYPES):
        chosen += _sample(per_type[signal_type], share + (i < extra), rng)
    chosen.sort(key=lambda s: s.id)
    urls = _urls(
        conn,
        "SELECT signal_id AS key, a.url FROM shift_signal_articles sa JOIN articles a "
        "ON a.id = sa.article_id WHERE signal_id = ANY(:keys) ORDER BY signal_id, rank",
        [s.id for s in chosen],
    )
    return [
        {
            "signal_id": s.id,
            "signal_type": s.signal_type,
            "topic_id": s.topic_id,
            "onset": s.period_start.date().isoformat(),
            "article_urls": " ".join(urls.get(s.id, [])),
            "judgement": "",
            "notes": "",
        }
        for s in chosen
    ]


def _urls(conn: sa.Connection, query: str, keys: Sequence[object]) -> dict[object, list[str]]:
    urls: dict[object, list[str]] = {}
    for row in conn.execute(sa.text(query), {"keys": list(keys)}):
        found = urls.setdefault(row.key, [])
        if len(found) < ARTICLES_PER_ROW:
            found.append(row.url)
    return urls


def _label_rows(conn: sa.Connection, run_name: str, size: int, rng: random.Random) -> list[dict]:
    labels = conn.execute(
        sa.text(
            "SELECT l.checkpoint_id, l.topic_id, c.period_start, l.label FROM topic_labels l "
            "JOIN topic_checkpoints c ON c.id = l.checkpoint_id WHERE c.run_name = :run "
            "ORDER BY l.checkpoint_id, l.topic_id"
        ),
        {"run": run_name},
    ).all()
    chosen = sorted(_sample(labels, size, rng), key=lambda r: (r.checkpoint_id, r.topic_id))
    rows = []
    for label in chosen:
        # The topic's articles of that period, nearest to its centre first.
        urls = conn.execute(
            sa.text(
                "SELECT a.url FROM topic_assignments t JOIN articles a ON a.id = t.article_id "
                "WHERE t.checkpoint_id = :checkpoint AND t.topic_id = :topic "
                "ORDER BY t.distance, a.id LIMIT :n"
            ),
            {"checkpoint": label.checkpoint_id, "topic": label.topic_id, "n": ARTICLES_PER_ROW},
        ).scalars()
        rows.append(
            {
                "checkpoint_id": label.checkpoint_id,
                "topic_id": label.topic_id,
                "period_start": label.period_start.date().isoformat(),
                "label": label.label,
                "article_urls": " ".join(urls),
                "judgement": "",
                "notes": "",
            }
        )
    return rows


def _write(path: Path, columns: Sequence[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_sample(
    engine: sa.Engine,
    run_name: str,
    out_dir: Path,
    shifts: int = 150,
    topic_labels: int = 50,
    seed: int = 42,
    overwrite: bool = False,
) -> tuple[int, int]:
    """Write the two templates into `out_dir`; returns the rows written to each."""
    paths = [out_dir / SHIFTS_FILE, out_dir / TOPIC_LABELS_FILE]
    if not overwrite and (existing := [str(p) for p in paths if p.exists()]):
        raise SampleError(f"{', '.join(existing)} exists; it may hold judgements")
    rng = random.Random(seed)
    with engine.connect() as conn:
        shift_rows = _shift_rows(conn, run_name, shifts, rng)
        label_rows = _label_rows(conn, run_name, topic_labels, rng)
    if not shift_rows and not label_rows:
        raise SampleError(f"run {run_name!r} has no signals or topic labels")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(paths[0], SHIFT_COLUMNS, shift_rows)
    _write(paths[1], LABEL_COLUMNS, label_rows)
    return len(shift_rows), len(label_rows)


@dataclass(frozen=True)
class SampleScore:
    rows: int
    judged: int
    counts: dict[str, Counter]
    """Judgement counts per group: per signal type for shifts, `all` for topic labels."""
    judgements: dict[int, str]
    """Judgement per signal ID (shifts) or row number (topic labels)."""

    @property
    def pending(self) -> bool:
        return self.judged == 0


def _read(path: Path, columns: Sequence[str], allowed: Sequence[str], key: str | None):
    try:
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
    except FileNotFoundError:
        return None
    for number, row in enumerate(rows, start=2):
        if missing := [c for c in columns if c not in row]:
            raise SampleError(f"{path}: missing columns {', '.join(missing)}")
        value = (row["judgement"] or "").strip()
        if value and value not in allowed:
            raise SampleError(
                f"{path}, line {number}: judgement {value!r} is not one of {', '.join(allowed)}"
            )
        row["judgement"] = value
        row["_key"] = int(row[key]) if key else number
    return rows


def _score(rows: list[dict], group: str | None) -> SampleScore:
    judged = [r for r in rows if r["judgement"]]
    counts: dict[str, Counter] = {}
    for row in judged:
        counts.setdefault(row[group] if group else "all", Counter())[row["judgement"]] += 1
    return SampleScore(len(rows), len(judged), counts, {r["_key"]: r["judgement"] for r in judged})


def score_shifts(path: Path) -> SampleScore | None:
    """Judgements of a filled shifts file; None when the file does not exist."""
    rows = _read(path, SHIFT_COLUMNS, SHIFT_JUDGEMENTS, "signal_id")
    return None if rows is None else _score(rows, "signal_type")


def score_topic_labels(path: Path) -> SampleScore | None:
    rows = _read(path, LABEL_COLUMNS, LABEL_JUDGEMENTS, None)
    return None if rows is None else _score(rows, None)


def precision(counts: Counter) -> float | None:
    """Share of judged shifts that are real (not `noise`)."""
    total = sum(counts.values())
    return (total - counts["noise"]) / total if total else None


def format_scores(shifts: SampleScore | None, labels: SampleScore | None) -> str:
    lines = []
    if shifts is None:
        lines.append(f"shifts: no {SHIFTS_FILE}")
    else:
        lines.append(f"shifts: {shifts.judged} of {shifts.rows} judged")
        for group, counts in sorted(shifts.counts.items()):
            share = precision(counts)
            detail = ", ".join(f"{counts[j]} {j}" for j in SHIFT_JUDGEMENTS)
            lines.append(f"  {group}: {detail}; real shifts {share:.0%}")
    if labels is None:
        lines.append(f"topic labels: no {TOPIC_LABELS_FILE}")
    else:
        lines.append(f"topic labels: {labels.judged} of {labels.rows} judged")
        counts = labels.counts.get("all", Counter())
        if labels.judged:
            lines.append("  " + ", ".join(f"{counts[j]} {j}" for j in LABEL_JUDGEMENTS))
    return "\n".join(lines)
