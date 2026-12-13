"""Point-target lifecycle, conditional Gaussian moments and particle prediction."""

from dataclasses import replace

import numpy as np
import pytest

from bp_filters import BPParameters, Detection, Model, Radar, RangeBearing, make_filter
from bp_filters.filters.bp_pf import moments
from bp_filters.util.kinematics import Observations, motion, radar_covariance

NAMES = ("bp-ekf", "bp-pf", "ne_bp")


def tracker(name, **kwargs):
    if name != "bp-ekf":
        kwargs.setdefault("seed", 7)
    return make_filter(name, **kwargs)


@pytest.mark.parametrize("name", NAMES)
def test_empty_scans_confirmation_misses_and_id_monotonicity(name):
    t = tracker(name)
    assert t.step([Detection(10, 5, vx=2)]) == []
    (first,) = t.step([Detection(11, 5)], dt=0.5)
    assert first.track_id == 1
    assert 0.5 < first.weight <= 1
    assert first.mean == pytest.approx([11, 5, 2, 0], abs=0.22)
    first.mean[:] = -100
    first.covariance[:] = -100
    for i in range(2, 6):
        (result,) = t.step([Detection(10 + i, 5)], dt=0.5)
        assert np.linalg.eigvalsh(result.covariance).min() >= -1e-10
    (missing,) = t.step([], dt=0.5)
    assert missing.track_id == 1 and missing.mean[0] == pytest.approx(16, abs=0.4)
    for _ in range(12):
        assert len(t.step([])) <= 1
    assert not t.tracks
    assert t.estimate_cardinality() == 0
    for i in range(4):
        new = t.step([Detection(45 + i, 40)])
    assert len(new) == 1 and new[0].track_id > 1


@pytest.mark.parametrize("name", ["bp-ekf", "bp-pf"])
def test_birth_odds_and_bernoulli_update_when_unobserved(name):
    model = Model(
        clutter_rate=1,
        initial_birth_rate=2,
        detection_probability=0.8,
        survival_probability=0.75,
    )
    t = tracker(name, model=model)
    (result,) = t.step([Detection(60, -1)])
    existence = 1.6 / 2.6
    assert result.weight == pytest.approx(existence)
    assert t.step([]) == []
    expected = (0.75 * existence * 0.2) / (1 - 0.75 * existence * 0.8)
    assert t.estimate_cardinality() == pytest.approx(expected)


@pytest.mark.parametrize("name", NAMES)
def test_native_polar_and_original_degree_format_agree_across_wrap(name):
    radar = Radar(position=(15.0, -20.0), max_range=160)
    a, b = tracker(name, radar=radar), tracker(name, radar=radar)
    for bearing in [179.9, -179.9, 180.1, -180.05]:
        x = a.step_polar([[75.0], [bearing]])
        y = b.step([RangeBearing(75.0, np.deg2rad(bearing))])
        assert len(x) == len(y)
    assert len(x) == 1 and x[0].track_id == 1
    np.testing.assert_allclose(x[0].mean, y[0].mean)
    assert x[0].mean[:2] == pytest.approx([-60, -20], abs=0.5)


@pytest.mark.parametrize("name", NAMES)
def test_invalid_scan_fails_before_advancing_filter(name):
    t = tracker(name)
    t.step([Detection(0, 0, 1, 0)])
    original = t.tracks[0].state.mean.copy()
    for dt in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="dt"):
            t.step([], dt=dt)
    with pytest.raises(ValueError, match="radar"):
        t.step([RangeBearing(10, 0)])
    with pytest.raises(ValueError, match="radar"):
        t.step_polar([[1], [1]])
    np.testing.assert_array_equal(original, t.tracks[0].state.mean)


def test_gaussian_mixture_includes_uncertainty_between_competing_hits():
    model = Model(initial_birth_rate=2, birth_rate=0, acceleration_std=0, velocity_std=1)
    t = tracker("bp-ekf", model=model)
    t.step([Detection(10, 0)])
    t.step([Detection(8, 0), Detection(12, 0)])
    result = t.tracks[0]
    np.testing.assert_allclose(result.state.mean, [10, 0, 0, 0])
    # P = [[2,1],[1,1]] per axis, S = 3. Hits shift x by ±4/3.
    weight = t.association.hit.sum() / result.existence
    assert result.state.covariance[0, 0] == pytest.approx(
        (1 - weight) * 2 + weight * (2 / 3 + 16 / 9)
    )
    assert result.state.covariance[1, 1] == pytest.approx((1 - weight) * 2 + weight * (2 / 3))


def test_particle_process_noise_uses_same_acceleration_for_velocity_and_position():
    tracker = make_filter("bp-pf", num_particles=60_000, seed=10)
    f, b = motion(1.7, 0.15)
    zero = moments(np.zeros((tracker.num_particles, 4)))
    prediction = tracker.predict(zero, f, b)
    np.testing.assert_allclose(prediction.particles[:, :2], 0.85 * prediction.particles[:, 2:])
    np.testing.assert_allclose(prediction.covariance, b @ b.T, atol=0.001)
    deterministic = tracker.predict(zero, *motion(0.5, 0))
    assert not deterministic.particles.any()


def test_particle_and_ekf_posteriors_agree_for_linear_gaussian_sensor():
    model = Model(birth_rate=0.0, velocity_std=0.7)
    ekf = tracker("bp-ekf", model=model)
    pf = tracker("bp-pf", model=model, num_particles=60_000)
    for scan in [[Detection(10, 5)], [Detection(9.4, 5.2), Detection(11.5, 4.8)]]:
        ekf.step(scan)
        pf.step(scan)
    a, b = ekf.tracks[0], pf.tracks[0]
    assert a.existence == pytest.approx(b.existence, abs=0.002)
    np.testing.assert_allclose(a.state.mean, b.state.mean, atol=0.02)
    np.testing.assert_allclose(a.state.covariance, b.state.covariance, atol=0.02)


def test_radar_jacobian_and_inverse_covariance_use_radians_once():
    radar = Radar(position=(5, -2), range_std=3, bearing_std_deg=2)
    point = np.array([105.0, -2.0])
    scan = Observations([Detection(*point)], Model(), radar)
    gate = scan.gate(np.r_[point, 3, 0], np.eye(4))
    np.testing.assert_allclose(gate.jacobian, [[1, 0, 0, 0], [0, 0.01, 0, 0]])
    np.testing.assert_allclose(
        radar_covariance(point, radar), np.diag([9, (100 * np.deg2rad(2)) ** 2])
    )
    np.testing.assert_allclose(
        gate.jacobian @ scan.prior_covariance(0) @ gate.jacobian.T, scan.noise
    )


def test_moving_outside_field_of_view_is_not_treated_as_a_miss():
    t = tracker("bp-ekf", radar=Radar(max_range=50))
    t.step([Detection(49, 0, vx=10)])
    r = t.estimate_cardinality()
    t.step([])
    assert t.estimate_cardinality() == pytest.approx(t.model.survival_probability * r)


def test_low_existence_after_a_miss_avoids_cancellation():
    model = Model(detection_probability=1 - 1e-12, survival_probability=1)
    t = tracker("bp-ekf", model=model, params=BPParameters(existence_threshold=0))
    t.step([Detection(10, 4)])
    prior = t.estimate_cardinality()
    t.step([])
    expected = (
        prior * (1 - model.detection_probability) / (1 - prior * model.detection_probability)
    )
    assert t.estimate_cardinality() == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "measurements",
    [[], [10, 5], [[10, 4], [11, 5], [12, 6]], [[0], [1]], [[-1], [1]], [[2], [np.nan]]],
)
def test_invalid_degree_matrices(measurements):
    with pytest.raises(ValueError, match="2 × M"):
        Radar().detections(measurements)


@pytest.mark.parametrize("name", NAMES)
def test_no_birth_model_or_zero_detection_probability(name):
    for model in (
        Model(detection_probability=0),
        replace(Model(), initial_birth_rate=0, birth_rate=0),
    ):
        t = tracker(name, model=model)
        assert t.step([Detection(100, 20)]) == []
        assert t.step([Detection(100, 20)]) == []
        assert not t.tracks


@pytest.mark.parametrize(
    "bad",
    [
        lambda: Model(clutter_rate=0),
        lambda: Model(gate=0),
        lambda: Model(detection_probability=1.0),
        lambda: Model(velocity_std=np.inf),
        lambda: Model(birth_rate=-1),
        lambda: Radar(position=(1, np.nan)),
        lambda: Radar(range_std=0),
        lambda: RangeBearing(-1, 0),
        lambda: RangeBearing(1, np.inf),
        lambda: Detection(np.nan, 0),
        lambda: Detection(1, 2, score=-1),
        lambda: Detection(1, 2, appearance=(0, 1)),
        lambda: BPParameters(max_iterations=0),
        lambda: BPParameters(extraction_threshold=0.1, existence_threshold=0.2),
        lambda: make_filter("unknown"),
        lambda: make_filter("bp-pf", num_particles=1),
    ],
)
def test_invalid_models_and_observations(bad):
    with pytest.raises(ValueError):
        bad()
