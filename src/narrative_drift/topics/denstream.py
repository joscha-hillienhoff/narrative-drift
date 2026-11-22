"""DenStream (Cao et al., 2006) with stable topic IDs.

Online phase: every point either merges into the nearest potential micro-cluster (p-cluster), the
nearest outlier micro-cluster (o-cluster), or starts a new o-cluster. A cluster's weight, linear
sum (CF1) and squared sum (CF2) fade by `2 ** (-lambd * dt)`, where time counts points, so a
cluster that stops receiving points loses weight. Every `Tp` steps p-clusters whose weight fell
below `beta * mu` are retired and o-clusters below their lower weight limit `xi` are dropped.

A p-cluster is a topic. It receives a topic ID when it is promoted from an o-cluster and keeps it
until it is retired, so IDs stay stable across periods and checkpoints.

The offline (macro) phase groups topics into macro clusters by average-linkage agglomeration of
their centres, cut at `epsilon`. The paper's rule instead joins p-clusters whose centres lie
within `2 * epsilon`, which is single linkage: on sentence embeddings neighbouring topics lie
closer than `epsilon` to each other, so that rule chains every topic into one macro cluster.

Only the CF vectors are kept, not the member points, so memory does not grow with the stream.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist


@dataclass
class MicroCluster:
    """Faded cluster feature vector `(weight, CF1, CF2)` as of time `updated_at`."""

    weight: float
    cf1: np.ndarray
    cf2: np.ndarray
    created_at: int
    updated_at: int

    @classmethod
    def from_point(cls, point: np.ndarray, time: int) -> "MicroCluster":
        return cls(1.0, point.copy(), point * point, created_at=time, updated_at=time)

    @property
    def center(self) -> np.ndarray:
        return self.cf1 / self.weight

    def fade(self, time: int, lambd: float) -> None:
        """Bring the cluster forward to `time`; fading does not move its centre."""
        factor = 2.0 ** (-lambd * (time - self.updated_at))
        self.weight *= factor
        self.cf1 = self.cf1 * factor
        self.cf2 = self.cf2 * factor
        self.updated_at = time

    def radius_with(self, point: np.ndarray) -> float:
        """Radius the cluster would have after absorbing `point` (call `fade` first)."""
        weight = self.weight + 1.0
        cf1 = self.cf1 + point
        cf2 = self.cf2 + point * point
        squared = cf2.sum() / weight - float(cf1 @ cf1) / weight**2
        return math.sqrt(max(squared, 0.0))

    def add(self, point: np.ndarray) -> None:
        self.weight += 1.0
        self.cf1 = self.cf1 + point
        self.cf2 = self.cf2 + point * point


class DenStream:
    """Streaming density-based clustering whose p-clusters carry stable topic IDs."""

    def __init__(
        self,
        epsilon: float,
        beta: float,
        mu: float,
        lambd: float,
        outlier_factor: float = 1.0,
    ) -> None:
        if epsilon <= 0 or lambd <= 0:
            raise ValueError("epsilon and lambd must be positive")
        if not 0 < beta <= 1 or beta * mu <= 1:
            raise ValueError("beta must be in (0, 1] and beta * mu greater than 1")
        self.epsilon = epsilon
        self.beta = beta
        self.mu = mu
        self.lambd = lambd
        self.outlier_factor = outlier_factor
        # Minimal time for a p-cluster to fade below beta * mu (paper, Lemma 3.1).
        self.tp = max(1, math.ceil(math.log2(beta * mu / (beta * mu - 1)) / lambd))
        self.p_clusters: dict[int, MicroCluster] = {}
        self.o_clusters: list[MicroCluster] = []
        self.time = 0
        self.next_id = 0

    def learn(self, points: np.ndarray) -> dict[int, np.ndarray]:
        """Feed `points` one by one, in order. Returns the topics retired, by ID, with centres."""
        retired: dict[int, np.ndarray] = {}
        for point in np.asarray(points, dtype=np.float64):
            self._merge(point)
            if self.time % self.tp == 0:
                retired |= self._prune()
            self.time += 1
        return retired

    def _merge(self, point: np.ndarray) -> None:
        if self.p_clusters:
            topic_id = self._nearest(list(self.p_clusters.items()), point)
            cluster = self.p_clusters[topic_id]
            cluster.fade(self.time, self.lambd)
            if cluster.radius_with(point) <= self.epsilon:
                cluster.add(point)
                return
        if self.o_clusters:
            index = self._nearest(list(enumerate(self.o_clusters)), point)
            cluster = self.o_clusters[index]
            cluster.fade(self.time, self.lambd)
            if cluster.radius_with(point) <= self.epsilon:
                cluster.add(point)
                if cluster.weight > self.beta * self.mu:
                    del self.o_clusters[index]
                    self.p_clusters[self.next_id] = cluster
                    self.next_id += 1
                return
        self.o_clusters.append(MicroCluster.from_point(point, self.time))

    @staticmethod
    def _nearest(clusters: list[tuple[int, MicroCluster]], point: np.ndarray) -> int:
        centers = np.stack([cluster.center for _, cluster in clusters])
        return clusters[int(np.linalg.norm(centers - point, axis=1).argmin())][0]

    def _prune(self) -> dict[int, np.ndarray]:
        retired = {}
        for topic_id, cluster in list(self.p_clusters.items()):
            cluster.fade(self.time, self.lambd)
            if cluster.weight < self.beta * self.mu:
                retired[topic_id] = cluster.center
                del self.p_clusters[topic_id]
        kept = []
        for cluster in self.o_clusters:
            cluster.fade(self.time, self.lambd)
            if cluster.weight >= self._xi(cluster.created_at):
                kept.append(cluster)
        self.o_clusters = kept
        return retired

    def _xi(self, created_at: int) -> float:
        """Lower weight limit of an o-cluster created at `created_at`."""
        decay = 2.0 ** (-self.lambd * self.tp)
        return (2.0 ** (-self.lambd * (self.time - created_at + self.tp)) - 1) / (decay - 1)

    def centers(self) -> dict[int, np.ndarray]:
        """Centre of every p-cluster, by topic ID."""
        return {topic_id: cluster.center for topic_id, cluster in self.p_clusters.items()}

    def assign(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest topic per point and its distance; topic -1 beyond `epsilon * outlier_factor`.

        The distance is NaN when there is no p-cluster yet.
        """
        points = np.asarray(points, dtype=np.float64)
        if not self.p_clusters:
            return np.full(len(points), -1), np.full(len(points), np.nan)
        topic_ids = np.array(list(self.p_clusters))
        distances = cdist(points, np.stack([c.center for c in self.p_clusters.values()]))
        nearest = distances.argmin(axis=1)
        nearest_distance = distances[np.arange(len(points)), nearest]
        labels = np.where(
            nearest_distance > self.epsilon * self.outlier_factor, -1, topic_ids[nearest]
        )
        return labels, nearest_distance

    def macro_clusters(self) -> dict[int, int]:
        """Macro-cluster label per topic, numbered by each macro cluster's lowest topic ID."""
        topic_ids = sorted(self.p_clusters)
        if len(topic_ids) < 2:
            return dict.fromkeys(topic_ids, 0)
        centers = np.stack([self.p_clusters[t].center for t in topic_ids])
        groups = fcluster(linkage(centers, method="average"), self.epsilon, criterion="distance")
        numbering: dict[int, int] = {}
        return {
            topic_id: numbering.setdefault(int(group), len(numbering))
            for topic_id, group in zip(topic_ids, groups, strict=True)
        }
