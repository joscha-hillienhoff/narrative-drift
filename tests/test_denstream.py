import math

import numpy as np
import pytest

from narrative_drift.topics.denstream import DenStream, MicroCluster


def blob(center: tuple[float, float], n: int, seed: int, spread: float = 0.1) -> np.ndarray:
    return np.random.default_rng(seed).normal(center, spread, (n, 2))


def model(**overrides: float) -> DenStream:
    params = {"epsilon": 0.5, "beta": 0.5, "mu": 5.0, "lambd": 0.05} | overrides
    return DenStream(**params)


def test_micro_cluster_radius_is_the_rms_distance_to_the_centre() -> None:
    cluster = MicroCluster.from_point(np.array([0.0, 0.0]), time=0)
    cluster.add(np.array([2.0, 0.0]))
    assert cluster.center.tolist() == [1.0, 0.0]
    assert cluster.radius_with(np.array([1.0, 0.0])) == pytest.approx(math.sqrt(2 / 3))


def test_fading_halves_weight_without_moving_the_centre() -> None:
    cluster = MicroCluster.from_point(np.array([1.0, 3.0]), time=0)
    cluster.fade(10, lambd=0.1)
    assert cluster.weight == pytest.approx(0.5)
    assert cluster.center == pytest.approx([1.0, 3.0])


def test_tp_follows_the_paper() -> None:
    # Tp = ceil(1 / lambda * log2(beta * mu / (beta * mu - 1)))
    assert model().tp == math.ceil(20 * math.log2(2.5 / 1.5))


def test_dense_points_give_birth_to_one_topic() -> None:
    stream = model()
    assert stream.learn(blob((0, 0), 2, seed=1)) == {}
    assert stream.centers() == {}  # weight 2 is below beta * mu: still an outlier micro-cluster

    stream.learn(blob((0, 0), 30, seed=2))
    assert list(stream.centers()) == [0]
    assert stream.centers()[0] == pytest.approx([0, 0], abs=0.1)
    assert stream.o_clusters == []


def test_nearby_points_merge_into_the_existing_topic() -> None:
    stream = model()
    stream.learn(blob((0, 0), 30, seed=1))
    weight = stream.p_clusters[0].weight
    stream.learn(blob((0.05, 0), 10, seed=2))
    assert list(stream.centers()) == [0]
    assert stream.p_clusters[0].weight > weight


def test_separate_groups_get_their_own_stable_ids() -> None:
    stream = model()
    stream.learn(blob((0, 0), 30, seed=1))
    stream.learn(blob((5, 5), 30, seed=2))
    stream.learn(blob((0, 0), 10, seed=3))
    assert sorted(stream.centers()) == [0, 1]
    assert stream.centers()[1] == pytest.approx([5, 5], abs=0.1)
    labels, distances = stream.assign(np.array([[0.0, 0.1], [5.1, 5.0]]))
    assert labels.tolist() == [0, 1]
    assert (distances < 0.5).all()


def test_a_topic_without_new_points_fades_out_and_its_id_is_not_reused() -> None:
    stream = model()
    stream.learn(blob((0, 0), 30, seed=1))
    retired = stream.learn(blob((5, 5), 200, seed=2))
    assert list(retired) == [0]
    assert retired[0] == pytest.approx([0, 0], abs=0.1)
    assert list(stream.centers()) == [1]

    stream.learn(blob((0, 0), 30, seed=3))
    assert sorted(stream.centers()) == [1, 2]


def test_isolated_points_are_outliers_and_do_not_become_topics() -> None:
    stream = model()
    stream.learn(blob((0, 0), 30, seed=1))
    stream.learn(np.array([[10.0, 10.0]]))
    assert list(stream.centers()) == [0]
    assert len(stream.o_clusters) == 1

    labels, _ = stream.assign(np.array([[10.0, 10.0], [0.0, 0.0]]))
    assert labels.tolist() == [-1, 0]

    # The lone outlier micro-cluster never reaches its weight limit and is dropped.
    stream.learn(blob((0, 0), 2 * stream.tp, seed=2))
    assert stream.o_clusters == []


def test_outlier_factor_widens_the_assignment_radius() -> None:
    point = np.array([[0.8, 0.0]])
    for factor, expected in [(1.0, -1), (2.0, 0)]:
        stream = model(outlier_factor=factor)
        stream.learn(blob((0, 0), 30, seed=1, spread=0.01))
        assert stream.assign(point)[0].tolist() == [expected]


def test_assign_without_topics() -> None:
    labels, distances = model().assign(np.zeros((2, 2)))
    assert labels.tolist() == [-1, -1]
    assert np.isnan(distances).all()


def test_macro_clusters_cut_average_linkage_at_epsilon() -> None:
    stream = model()  # epsilon 0.5
    centers = [(0, 0), (0.3, 0), (0.6, 0), (0.9, 0), (5, 5), (5.2, 5)]
    for topic_id, center in enumerate(centers):
        stream.p_clusters[topic_id] = MicroCluster.from_point(np.array(center, float), time=0)
    # Each neighbour is within epsilon, so single linkage would chain 0 to 3 into one group;
    # average linkage splits the chain where the mean distance between groups exceeds epsilon.
    assert stream.macro_clusters() == {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}


def test_macro_clusters_with_one_or_no_topic() -> None:
    stream = model()
    assert stream.macro_clusters() == {}
    stream.p_clusters[3] = MicroCluster.from_point(np.zeros(2), time=0)
    assert stream.macro_clusters() == {3: 0}


def test_learning_is_deterministic() -> None:
    def run() -> dict[int, list[float]]:
        stream = model()
        for seed, center in enumerate([(0, 0), (5, 5), (0, 0), (2, 8)]):
            stream.learn(blob(center, 25, seed=seed))
        return {topic: center.tolist() for topic, center in stream.centers().items()}

    assert run() == run()


@pytest.mark.parametrize(
    "params",
    [
        {"epsilon": 0.0},
        {"lambd": 0.0},
        {"beta": 1.5},
        {"beta": 0.2, "mu": 5.0},
    ],
)
def test_rejects_invalid_parameters(params: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        model(**params)
