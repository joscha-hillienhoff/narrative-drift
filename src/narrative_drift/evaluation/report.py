"""The evaluation report of a run: metrics from the database, written as Markdown with figures.

`build_report` reads a run's signals, topic states, checkpoints, interpretations and (when
present) a filled labelled sample, and computes the metrics of `metrics` and `topics.quality`.
`write_report` writes `report.md` and its figures (`figures/*.png`) into a directory. The report
holds no dates of its own making, so regenerating it from the same run gives the same files.
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import sqlalchemy as sa

from narrative_drift.evaluation import labels, metrics
from narrative_drift.evaluation.events import Event
from narrative_drift.evaluation.metrics import ANY, Detection, LagWindow, Recall
from narrative_drift.llm.prompts import CONTENT_SHIFT, NARRATIVE_SHIFT
from narrative_drift.signals.detect import SIGNAL_TYPES
from narrative_drift.topics import quality, store

MAX_LAGS = list(range(0, 29))
"""Maximum lags in days of the recall-by-lag figure."""
COHERENCE_TERMS = 10
TYPE_COLOURS = {
    "birth": "#2a7f62",
    "death": "#8c564b",
    "volume": "#d1495b",
    "drift": "#3c6e9f",
    ANY: "#222222",
}


class ReportError(ValueError):
    """The report cannot be built as requested."""


@dataclass(frozen=True)
class RunSummary:
    name: str
    period: str
    embedding_model: str
    first_period: str
    last_period: str
    checkpoints: int
    articles: int
    topics: int


@dataclass(frozen=True)
class GroundingRow:
    signal_type: str
    signals: int
    interpreted: int
    scored: int
    """Interpretations with a term coverage (the model cited at least one keyword)."""
    mean_coverage: float | None
    low_grounding: int


@dataclass(frozen=True)
class EvaluationReport:
    run: RunSummary
    events_file: str
    window: LagWindow
    detections: list[Detection]
    recall: dict[str, Recall]
    recall_by_lag: dict[str, list[float | None]]
    rates: dict[str, tuple[int, float | None]]
    topic_months: float
    quality: list[quality.CheckpointQuality]
    coherence: list[float | None]
    grounding: list[GroundingRow]
    shifts: labels.SampleScore | None
    topic_labels: labels.SampleScore | None
    labels_dir: str
    classification_agreement: tuple[int, int]
    """(agreeing, compared): judged content or narrative shifts against the model's call."""


def _run_summary(conn: sa.Connection, run_name: str) -> RunSummary:
    row = conn.execute(
        sa.text(
            "SELECT count(*) AS checkpoints, min(period_start) AS first, max(period_start) AS last,"
            " (array_agg(params ORDER BY period_start))[1] AS params"
            " FROM topic_checkpoints WHERE run_name = :run"
        ),
        {"run": run_name},
    ).one()
    if not row.checkpoints:
        raise ReportError(f"run {run_name!r} has no checkpoints")
    counts = conn.execute(
        sa.text(
            "SELECT count(*) AS articles, count(DISTINCT t.topic_id) AS topics"
            " FROM topic_assignments t JOIN topic_checkpoints c ON c.id = t.checkpoint_id"
            " WHERE c.run_name = :run"
        ),
        {"run": run_name},
    ).one()
    return RunSummary(
        name=run_name,
        period=row.params["period"],
        embedding_model=row.params["embedding_model"],
        first_period=row.first.date().isoformat(),
        last_period=row.last.date().isoformat(),
        checkpoints=row.checkpoints,
        articles=counts.articles,
        topics=counts.topics,
    )


def load_signals(conn: sa.Connection, run_name: str) -> list[metrics.SignalRecord]:
    """Every signal of the run with its terms: the topic's keywords at the onset and the
    signal's attributed keywords."""
    rows = conn.execute(
        sa.text(
            "SELECT s.id, s.signal_type, s.topic_id, c.period_start, c.period_end, ts.keywords,"
            " array(SELECT k.term FROM shift_signal_keywords k WHERE k.signal_id = s.id) AS terms"
            " FROM shift_signals s JOIN topic_checkpoints c ON c.id = s.checkpoint_id"
            " LEFT JOIN topic_states ts"
            "   ON ts.checkpoint_id = s.checkpoint_id AND ts.topic_id = s.topic_id"
            " WHERE c.run_name = :run ORDER BY s.id"
        ),
        {"run": run_name},
    )
    return [
        metrics.SignalRecord(
            id=row.id,
            signal_type=row.signal_type,
            topic_id=row.topic_id,
            period_start=row.period_start.date(),
            period_end=row.period_end.date(),
            terms=frozenset([k["term"] for k in row.keywords or []] + list(row.terms)),
        )
        for row in rows
    ]


def _active_topic_days(conn: sa.Connection, run_name: str) -> float:
    days = conn.execute(
        sa.text(
            "SELECT coalesce(sum(extract(epoch FROM c.period_end - c.period_start)), 0) / 86400"
            " FROM topic_states ts JOIN topic_checkpoints c ON c.id = ts.checkpoint_id"
            " WHERE c.run_name = :run AND ts.status = 'active'"
        ),
        {"run": run_name},
    ).scalar_one()
    return float(days)


def _coherence(conn: sa.Connection, run_name: str) -> list[float | None]:
    """Keyword coherence of every topic, from its keywords at its last checkpoint and the
    co-occurrence of terms in the run's articles (tokenised by the run's vocabulary)."""
    latest = store.latest_checkpoint(conn, run_name)
    if latest is None:
        return []
    vocabulary = latest.state.vocabulary
    topic_terms = [
        [k["term"] for k in keywords[:COHERENCE_TERMS]]
        for keywords in conn.execute(
            sa.text(
                "SELECT DISTINCT ON (ts.topic_id) ts.keywords FROM topic_states ts"
                " JOIN topic_checkpoints c ON c.id = ts.checkpoint_id"
                " WHERE c.run_name = :run AND jsonb_array_length(ts.keywords::jsonb) > 0"
                " ORDER BY ts.topic_id, c.period_start DESC"
            ),
            {"run": run_name},
        ).scalars()
    ]
    documents = [
        vocabulary.tokens(text)
        for text in conn.execute(
            sa.text(
                "SELECT a.keyword_text FROM topic_assignments t"
                " JOIN topic_checkpoints c ON c.id = t.checkpoint_id"
                " JOIN articles a ON a.id = t.article_id"
                " WHERE c.run_name = :run AND a.keyword_text IS NOT NULL"
            ),
            {"run": run_name},
        ).scalars()
    ]
    return metrics.keyword_coherence(topic_terms, documents)


def _grounding(conn: sa.Connection, run_name: str) -> list[GroundingRow]:
    rows = conn.execute(
        sa.text(
            "SELECT s.signal_type, count(*) AS signals, count(i.signal_id) AS interpreted,"
            " count(i.term_coverage) AS scored, avg(i.term_coverage) AS mean_coverage,"
            " count(*) FILTER (WHERE i.low_grounding) AS low"
            " FROM shift_signals s JOIN topic_checkpoints c ON c.id = s.checkpoint_id"
            " LEFT JOIN shift_interpretations i ON i.signal_id = s.id"
            " WHERE c.run_name = :run GROUP BY s.signal_type"
        ),
        {"run": run_name},
    )
    by_type = {row.signal_type: row for row in rows}
    result = []
    for signal_type in SIGNAL_TYPES:
        row = by_type.get(signal_type)
        result.append(
            GroundingRow(
                signal_type,
                row.signals if row else 0,
                row.interpreted if row else 0,
                row.scored if row else 0,
                float(row.mean_coverage) if row and row.mean_coverage is not None else None,
                row.low if row else 0,
            )
        )
    return result


def _classification_agreement(
    conn: sa.Connection, run_name: str, shifts: labels.SampleScore | None
) -> tuple[int, int]:
    if shifts is None:
        return 0, 0
    calls = dict(
        conn.execute(
            sa.text(
                "SELECT i.signal_id, i.classification FROM shift_interpretations i"
                " JOIN shift_signals s ON s.id = i.signal_id"
                " JOIN topic_checkpoints c ON c.id = s.checkpoint_id"
                " WHERE c.run_name = :run AND i.classification IS NOT NULL"
            ),
            {"run": run_name},
        ).all()
    )
    kinds = (CONTENT_SHIFT, NARRATIVE_SHIFT)
    compared = [
        (judgement, calls[signal_id])
        for signal_id, judgement in shifts.judgements.items()
        if judgement in kinds and calls.get(signal_id) in kinds
    ]
    return sum(a == b for a, b in compared), len(compared)


def build_report(
    engine: sa.Engine,
    run_name: str,
    events: Sequence[Event],
    events_file: str,
    window: LagWindow,
    labels_dir: Path,
) -> EvaluationReport:
    shifts = labels.score_shifts(labels_dir / labels.SHIFTS_FILE)
    topic_labels = labels.score_topic_labels(labels_dir / labels.TOPIC_LABELS_FILE)
    with engine.connect() as conn:
        run = _run_summary(conn, run_name)
        signals = load_signals(conn, run_name)
        months = metrics.topic_months([_active_topic_days(conn, run_name)])
        coherence = _coherence(conn, run_name)
        grounding = _grounding(conn, run_name)
        agreement = _classification_agreement(conn, run_name, shifts)
    detections = metrics.detect(events, signals, window)
    return EvaluationReport(
        run=run,
        events_file=events_file,
        window=window,
        detections=detections,
        recall=metrics.recall(detections),
        recall_by_lag=metrics.recall_by_lag(events, signals, window.min_days, MAX_LAGS),
        rates=metrics.signal_rates(signals, months),
        topic_months=months,
        quality=quality.run_quality(engine, run_name),
        coherence=coherence,
        grounding=grounding,
        shifts=shifts,
        topic_labels=topic_labels,
        labels_dir=str(labels_dir),
        classification_agreement=agreement,
    )


def _number(value: float | None, digits: int = 3) -> str:
    return "-" if value is None or math.isnan(value) else f"{value:.{digits}f}"


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _mean(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None and not math.isnan(v)]
    return statistics.fmean(known) if known else None


def _median(values: Sequence[float | None]) -> float | None:
    known = [v for v in values if v is not None and not math.isnan(v)]
    return statistics.median(known) if known else None


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str = "") -> list[str]:
    align = align or "l" + "r" * (len(header) - 1)
    rule = ["---:" if a == "r" else "---" for a in align]
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(rule) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _event_title(event: Event) -> str:
    return f"[{event.title}]({event.url})" if event.url else event.title


def _detected_by(detection: Detection) -> str:
    if not detection.signals:
        return "-"
    parts = []
    for signal in detection.signals:
        lag = (signal.period_start - detection.event.date).days
        parts.append(f"{signal.signal_type} (topic {signal.topic_id}, onset {lag:+d} d)")
    return "; ".join(dict.fromkeys(parts))


def _quality_summary(rows: Sequence[quality.CheckpointQuality]) -> list[list[str]]:
    total = sum(r.articles for r in rows)
    outliers = (
        sum(r.outlier_share * r.articles for r in rows if r.articles) / total if total else None
    )
    metrics_ = [
        ("silhouette (higher is better)", [r.silhouette for r in rows]),
        ("Davies-Bouldin index (lower is better)", [r.davies_bouldin for r in rows]),
        ("ARI against the previous checkpoint", [r.ari_previous for r in rows]),
        ("topics with articles per checkpoint", [float(r.topics) for r in rows]),
    ]
    table = [
        [
            name,
            _number(_mean(values)),
            _number(_median(values)),
            str(sum(v is not None for v in values)),
        ]
        for name, values in metrics_
    ]
    table.append(["outlier share (all articles)", _share(outliers), "", str(len(rows))])
    return table


def render_markdown(report: EvaluationReport) -> str:
    run = report.run
    positives = [d for d in report.detections if not d.event.negative]
    negatives = [d for d in report.detections if d.event.negative]
    lines = [
        f"# Evaluation of run `{run.name}`",
        "",
        "Generated by `narrative-drift eval report`. Definitions are in the README's "
        "Evaluation section.",
        "",
        *_table(
            ["run", "value"],
            [
                [
                    "periods",
                    f"{run.checkpoints} {run.period}s, {run.first_period} to {run.last_period}",
                ],
                ["embedding model", f"`{run.embedding_model}`"],
                ["articles processed", str(run.articles)],
                ["topics that received articles", str(run.topics)],
            ],
            "ll",
        ),
        "",
        "## Known-event recall",
        "",
        f"Events from `{report.events_file}`; a signal detects an event when its onset period "
        f"overlaps the lag window ({report.window}) and one of the event's terms is among the "
        f"signal's keywords. {len(positives)} events count towards recall; {len(negatives)} "
        f"negative {'event is' if len(negatives) == 1 else 'events are'} listed separately.",
        "",
        *_table(
            ["signal type", "events detected", "recall"],
            [[t, f"{r.detected} of {r.total}", _share(r.value)] for t, r in report.recall.items()],
        ),
        "",
        "![Recall by maximum lag](figures/recall_by_lag.png)",
        "",
        *_table(
            ["date", "event", "detected by"],
            [[d.event.date.isoformat(), _event_title(d.event), _detected_by(d)] for d in positives],
            "lll",
        ),
    ]
    if negatives:
        lines += [
            "",
            "Negative events, not expected to show as a shift (a match here is a false alarm or "
            "a coincidence):",
            "",
            *_table(
                ["date", "event", "matched by"],
                [
                    [d.event.date.isoformat(), _event_title(d.event), _detected_by(d)]
                    for d in negatives
                ],
                "lll",
            ),
        ]
    lines += [
        "",
        "## Signal rates",
        "",
        f"Signals per topic-month over {report.topic_months:.1f} topic-months of active topics. "
        "The event list is not exhaustive, so this is an upper bound of the false-alarm rate.",
        "",
        *_table(
            ["signal type", "signals", "per topic-month"],
            [[t, str(n), _number(rate)] for t, (n, rate) in report.rates.items()],
        ),
        "",
        "## Cluster quality",
        "",
        "Per checkpoint, in the run's PCA space, over the articles assigned in its period "
        "(`narrative-drift topics quality` prints every row).",
        "",
        *_table(["metric", "mean", "median", "checkpoints"], _quality_summary(report.quality)),
        "",
        f"Keyword coherence (NPMI of the top {COHERENCE_TERMS} keywords of each topic at its last "
        f"checkpoint, over the run's articles): mean {_number(_mean(report.coherence))}, median "
        f"{_number(_median(report.coherence))}, {sum(c is not None for c in report.coherence)} "
        "topics.",
        "",
        "![Cluster quality per checkpoint](figures/cluster_quality.png)",
        "",
        "## Grounding of interpretations",
        "",
        "Term coverage is the share of the keywords a model cites that occur in the attributed "
        "articles' keyword tokens; below 0.8 an interpretation is flagged as low grounding.",
        "",
        *_table(
            ["signal type", "signals", "interpreted", "with coverage", "mean coverage", "low"],
            [
                [
                    g.signal_type,
                    str(g.signals),
                    str(g.interpreted),
                    str(g.scored),
                    _number(g.mean_coverage),
                    str(g.low_grounding),
                ]
                for g in report.grounding
            ],
        ),
        "",
        "## Labelled sample",
        "",
        *_labelled_sample(report),
    ]
    return "\n".join(lines) + "\n"


def _labelled_sample(report: EvaluationReport) -> list[str]:
    shifts, topic_labels = report.shifts, report.topic_labels
    if (shifts is None or shifts.pending) and (topic_labels is None or topic_labels.pending):
        return [
            f"Pending: no judgements in `{report.labels_dir}` yet. Export a sample with "
            "`narrative-drift eval sample`, fill in its `judgement` column and generate this "
            "report again."
        ]
    lines = []
    if shifts is not None and not shifts.pending:
        rows = []
        for signal_type, counts in sorted(shifts.counts.items()):
            rows.append(
                [
                    signal_type,
                    *(str(counts[j]) for j in labels.SHIFT_JUDGEMENTS),
                    _share(labels.precision(counts)),
                ]
            )
        lines += [
            f"{shifts.judged} of {shifts.rows} sampled shifts judged.",
            "",
            *_table(["signal type", *labels.SHIFT_JUDGEMENTS, "real shifts"], rows),
            "",
        ]
        agree, compared = report.classification_agreement
        if compared:
            lines += [
                f"The model's content/narrative classification agrees with the judgement on "
                f"{agree} of {compared} judged shifts ({agree / compared:.0%}).",
                "",
            ]
    if topic_labels is not None and not topic_labels.pending:
        counts = topic_labels.counts.get("all")
        lines += [
            f"{topic_labels.judged} of {topic_labels.rows} sampled topic labels judged: "
            + ", ".join(f"{counts[j]} {j}" for j in labels.LABEL_JUDGEMENTS)
            + ".",
            "",
        ]
    return lines[:-1] if lines and lines[-1] == "" else lines


def _recall_figure(report: EvaluationReport, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(7, 3.6))
    for signal_type, values in report.recall_by_lag.items():
        y = [math.nan if v is None else v for v in values]
        axes.plot(
            MAX_LAGS,
            y,
            label=signal_type,
            color=TYPE_COLOURS[signal_type],
            linewidth=2.4 if signal_type == ANY else 1.6,
        )
    axes.axvline(report.window.max_days, color="#999999", linestyle=":", linewidth=1)
    axes.set_xlabel("maximum lag after the event (days)")
    axes.set_ylabel("recall")
    axes.set_ylim(-0.02, 1.02)
    axes.set_title(f"Known-event recall by lag, run {report.run.name}")
    axes.legend(frameon=False, ncol=5, loc="upper left", fontsize=8)
    axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _quality_figure(report: EvaluationReport, path: Path) -> None:
    rows = report.quality
    x = [r.period_start for r in rows]
    panels = [
        ("silhouette", [r.silhouette for r in rows]),
        ("Davies-Bouldin", [r.davies_bouldin for r in rows]),
        ("ARI vs previous", [r.ari_previous for r in rows]),
        ("outlier share", [r.outlier_share for r in rows]),
    ]
    figure, axes = plt.subplots(len(panels), 1, figsize=(7, 6.4), sharex=True)
    for ax, (name, values) in zip(axes, panels, strict=True):
        ax.plot(x, [math.nan if v is None else v for v in values], color="#3c6e9f", linewidth=1.2)
        ax.set_ylabel(name, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_title(f"Cluster quality per checkpoint, run {report.run.name}")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_report(report: EvaluationReport, out_dir: Path) -> Path:
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    # Fixed metadata keeps the PNG files byte-identical when the run has not changed.
    plt.rcParams["svg.hashsalt"] = "narrative-drift"
    _recall_figure(report, figures / "recall_by_lag.png")
    _quality_figure(report, figures / "cluster_quality.png")
    path = out_dir / "report.md"
    path.write_text(render_markdown(report))
    return path
