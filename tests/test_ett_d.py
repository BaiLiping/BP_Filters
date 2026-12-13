"""ETT-D regression tests with synthetic, ungrouped observations."""

import numpy as np
import pytest
from scipy.special import expit

from bp_filters import Detection, ExtendedModel, Radar, RangeBearing, make_filter
from bp_filters.util import extended_association as association
from bp_filters.util.extended_association import measurement_messages
from bp_filters.util.extent import expected_returns, turn, update_extent, visible_area
from bp_filters.util.kinematics import radar_covariance


def cloud(n):
    return np.random.default_rng(433).normal([80, 4], [1.4, 1.3], (n, 2))


def graph_for(t, points):
    births = [t.propose(z, i + 1) for i, z in enumerate(points[::-1])]
    return t.build_graph(points, births), births


def test_messages_exclude_self_even_when_one_claim_dominates():
    ratios = np.array([[4, 1], [1, 2], [2, 0.1]])
    result = measurement_messages(np.log(ratios))
    np.testing.assert_allclose(np.exp(result), 1 / (1 + ratios.sum(axis=0) - ratios))
    strong = measurement_messages(np.array([[10000.0], [np.log(4)], [-np.inf]]))
    assert strong[0, 0] == pytest.approx(-np.log(5))
    assert strong[1, 0] == pytest.approx(-10000)


def test_one_birth_per_return_reverse_order_and_only_lower_connections():
    t = make_filter("ett-d")
    points = cloud(5)
    graph, births = graph_for(t, points)
    np.testing.assert_array_equal(
        graph.connected, np.arange(5) <= np.arange(4, -1, -1)[:, None]
    )
    for b, anchor in zip(births, points[::-1], strict=True):
        np.testing.assert_array_equal(b.mean, np.r_[anchor, 0, 0, 0])
        np.testing.assert_allclose(
            b.covariance[:2, :2], b.extent + radar_covariance(anchor, t.radar)
        )
        np.testing.assert_allclose(np.diag(b.covariance)[2:], [np.pi**2, 100, 0.25])


def test_undamped_association_uses_every_raw_pass_including_last(monkeypatch):
    # This dense cloud has a two-cycle. Any averaging changes its trajectory.
    graph, _ = graph_for(make_filter("ett-d"), cloud(6))
    original = association.measurement_messages
    previous = []

    def store(claims):
        messages = original(claims)
        previous.append(messages.copy())
        return messages

    original_track = graph.track_messages

    def check_input(alpha):
        np.testing.assert_array_equal(alpha, previous[-1])
        return original_track(alpha)

    monkeypatch.setattr(association, "measurement_messages", store)
    monkeypatch.setattr(graph, "track_messages", check_input)
    result, iterations, converged = graph.solve()
    assert iterations == len(previous) == 100
    assert not converged
    np.testing.assert_array_equal(result, previous[-1])


def test_undamped_reference_sequence_recovers_after_a_two_cycle():
    # Reference values from the single-sensor ETT-D recursion with raw BP passes.
    # A six-return scan oscillates. At pass 100 none of its proposals survive.
    tracker = make_filter("ett-d")
    points = cloud(6)
    assert tracker.step([Detection(*z) for z in points]) == []
    assert tracker.iterations == 100 and not tracker.converged
    assert not tracker.tracks

    (birth,) = tracker.step([Detection(*(z + [1, 0])) for z in points[:4]])
    assert tracker.converged and tracker.iterations == 6
    assert birth.track_id == 7
    assert birth.weight == pytest.approx(0.9877924603111)

    (track,) = tracker.step([Detection(*(z + [2, 0])) for z in points[:4]])
    assert tracker.converged and tracker.iterations == 5
    assert track.track_id == birth.track_id
    np.testing.assert_allclose(
        track.mean, [82.0877382348, 4.2446534367, 0, 0.9925314034, 0], atol=1e-8
    )
    np.testing.assert_allclose(
        track.extent_covariance,
        [[3.1491344977, 0.1889027187], [0.1889027187, 1.7700064620]],
        atol=1e-8,
    )
    assert track.degrees_of_freedom == pytest.approx(13.9909823997)


def test_isolated_returns_are_pruned_and_empty_scan_is_well_defined():
    t = make_filter("ett-d")
    assert t.step([]) == []
    assert t.converged and t.iterations == 2
    assert t.step([Detection(60, 0), Detection(0, -80)]) == []
    assert not t.tracks
    assert t.next_id == 3
    with pytest.raises(ValueError):
        t.step([], dt=0)


def test_one_return_odds_include_the_poisson_zero_count_and_one_anchor():
    t = make_filter("ett-d")
    graph, candidates = graph_for(t, cloud(1))
    alpha, iterations, converged = graph.solve()
    assert iterations == 2 and converged
    t.update(graph, alpha, candidates)
    r = expected_returns(cloud(1)[0], np.eye(2) * 3, t.model, t.radar)
    lo = np.log(t.model.birth_rate) - r + np.log(r / t.model.clutter_rate)
    assert candidates[0].existence == pytest.approx(expit(lo))
    np.testing.assert_allclose(candidates[0].covariance[:2, :2], graph.spread[0])


def test_multireturn_estimate_and_subsequent_extent_update():
    t = make_filter("ett-d")
    (obj,) = t.step([Detection(*z) for z in cloud(4)])
    assert t.converged and t.iterations == 6 and obj.track_id == 1
    assert obj.mean == pytest.approx([80.0871130476, 4.2440409294, 0, 0, 0])
    assert obj.weight == pytest.approx(0.9873592334)
    assert obj.degrees_of_freedom == 10
    obj.mean[:] = -50
    (second,) = t.step([Detection(*(z + [1, 0])) for z in cloud(4)])
    assert second.track_id == 1
    assert second.degrees_of_freedom > 10
    assert np.linalg.eigvalsh(second.covariance).min() > 0
    assert np.linalg.eigvalsh(second.extent_covariance).min() > 0
    np.testing.assert_allclose(second.extent @ second.extent.T, second.extent_covariance)
    assert second.mean[0] > 80
    assert t.step([]) == []


def test_degree_input_matches_radian_input_with_displaced_sensor():
    radar = Radar(position=(-10, 4))
    a, b = [make_filter("ett-d", radar=radar) for _ in range(2)]
    xy = cloud(4)
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    radius = np.linalg.norm(xy, axis=1)
    (direct,) = a.step([RangeBearing(r, theta) for r, theta in zip(radius, angle, strict=True)])
    (matrix,) = b.step_polar(np.stack((radius, np.rad2deg(angle))))
    np.testing.assert_allclose(direct.mean, matrix.mean)
    np.testing.assert_allclose(direct.covariance, matrix.covariance)


@pytest.mark.parametrize("omega", [0.0, -0.5, 0.4])
def test_coordinated_turn_jacobian(omega):
    x = np.array([3, -3, 0.2, 1.5, omega])
    _, f = turn(x, 0.3)
    eps = 1e-6
    numerical = np.stack(
        [(turn(x + e, 0.3)[0] - turn(x - e, 0.3)[0]) / (2 * eps) for e in np.eye(5) * eps],
        axis=1,
    )
    np.testing.assert_allclose(f, numerical, atol=1e-8)


def test_visible_area_limits_and_resolution_cell_scaling():
    extent = np.diag([4.0, 1.0])
    radar, model = Radar(), ExtendedModel()
    assert visible_area(extent, np.zeros(2), 10) == pytest.approx(2 * np.pi)
    assert visible_area(extent, np.array([15, 0]), 10) == 0
    partial = visible_area(extent, np.array([10, 0]), 10)
    assert 0 < partial < np.pi
    near = expected_returns(np.array([45.0, 0]), extent, model, radar)
    far = expected_returns(np.array([90.0, 0]), extent, model, radar)
    assert near == pytest.approx(2 * far)


def test_certain_centroid_update_recovers_linear_kalman_posterior():
    mean, cov, extent = np.zeros(5), np.eye(5), np.eye(2) * 2
    z = np.array([[1.0, 0.0], [3.0, 0.0]])
    m, p, e, dof = update_extent(mean, cov, extent, 10.0, extent, z, np.ones(2))
    np.testing.assert_allclose(m, [1, 0, 0, 0, 0])
    np.testing.assert_allclose(p, np.diag([0.5, 0.5, 1, 1, 1]))
    np.testing.assert_allclose(e, np.diag([14 / 6, 8 / 6]))
    assert dof == 12


@pytest.mark.parametrize(
    "options",
    [
        {"initial_extent": ((1, 0), (0, -1))},
        {"degrees_of_freedom": 6},
        {"birth_rate": 0},
        {"cell_detection_probability": 2},
        {"aperture": 0},
    ],
)
def test_invalid_extent_model(options):
    with pytest.raises(ValueError):
        ExtendedModel(**options)
