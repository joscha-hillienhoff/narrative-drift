"""Cluster-quality metrics per checkpoint of a run.

All metrics use the run's PCA space, where the clustering happens, and the articles assigned in
each checkpoint's period:

- silhouette and Davies-Bouldin index over the articles assigned to a topic (outliers left out);
  undefined with fewer than two topics or no topic holding two articles;
- outlier share: articles farther than the outlier radius from every topic;
- ARI against the previous checkpoint: the previous period's articles labelled by the previous
  checkpoint and again by this one, compared with the adjusted Rand index (outliers count as one
  label). 1 means this period's update left the earlier assignments unchanged.
"""

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import sqlalchemy as sa
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

from narrative_drift.topics import store


@dataclass(frozen=True)
class CheckpointQuality:
    period_start: date
    articles: int
    topics: int
    outlier_share: float
    silhouette: float | None
    davies_bouldin: float | None
    ari_previous: float | None


def _separation(points: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    clustered = labels != -1
    points, labels = points[clustered], labels[clustered]
    n_labels = len(set(labels.tolist()))
    if n_labels < 2 or n_labels >= len(labels):
        return None, None
    return float(silhouette_score(points, labels)), float(davies_bouldin_score(points, labels))


def run_quality(engine: sa.Engine, run_name: str) -> list[CheckpointQuality]:
    rows = []
    previous: tuple[np.ndarray, np.ndarray] | None = None
    with engine.connect() as conn:
        for checkpoint in store.iter_checkpoints(conn, run_name):
            model_name = checkpoint.params["embedding_model"]
            labels, embeddings = store.load_assignments(conn, checkpoint.id, model_name)
            state = checkpoint.state
            points = state.reduce(embeddings) if len(labels) else np.empty((0, 0))
            silhouette, davies_bouldin = _separation(points, labels)
            ari = None
            if previous is not None and len(previous[0]):
                relabelled, _ = state.denstream.assign(previous[1])
                ari = float(adjusted_rand_score(previous[0], relabelled))
            rows.append(
                CheckpointQuality(
                    period_start=checkpoint.period_start.date(),
                    articles=len(labels),
                    topics=len(set(labels.tolist()) - {-1}),
                    outlier_share=float(np.mean(labels == -1)) if len(labels) else math.nan,
                    silhouette=silhouette,
                    davies_bouldin=davies_bouldin,
                    ari_previous=ari,
                )
            )
            previous = (labels, points)
    return rows


def format_table(rows: list[CheckpointQuality]) -> str:
    header = ("period", "articles", "topics", "outliers", "silhouette", "davies-bouldin", "ari")

    def number(value: float | None) -> str:
        return "-" if value is None or math.isnan(value) else f"{value:.3f}"

    lines = [
        (
            row.period_start.isoformat(),
            str(row.articles),
            str(row.topics),
            number(row.outlier_share),
            number(row.silhouette),
            number(row.davies_bouldin),
            number(row.ari_previous),
        )
        for row in rows
    ]
    widths = [max(len(cell) for cell in column) for column in zip(header, *lines, strict=True)]
    return "\n".join(
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        )
        for cells in (header, *lines)
    )
