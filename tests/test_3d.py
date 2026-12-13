"""Six-state BP for Cartesian and range, azimuth and elevation measurements."""

from pathlib import Path

import numpy as np
import pytest

from bp_filters import BPParameters, Detection, Model, Radar, RangeBearing, make_filter
from bp_filters.filters import ne_bp
from bp_filters.filters.point import State
from bp_filters.util.kinematics import Observations, motion, polar, radar_covariance
from bp_filters.util.neural import motion_features

POINT = ("bp-ekf", "bp-pf", "ne_bp")
RADAR = Radar(position=(3, -4, 7))


def spatial(name, radar=None, **options):
    if name != "bp-ekf":
        options["seed"] = 7
    if radar is None:
        options["model"] = Model(dimensions=3)
    return make_filter(name, radar=radar, **options)


@pytest.mark.parametrize("name", POINT)
@pytest.mark.parametrize("radar", [None, RADAR])
def test_track_climb_then_coast(name, radar):
    tracker = spatial(name, radar)
    assert tracker.model.dimensions == 3
    for i in range(12):
        reports = tracker.step([Detection(25, 12, z=15 + 0.75 * i, vz=0.75)])
        if i == 0:
            assert not reports
            assert 0 < tracker.tracks[0].existence < 0.1
    (report,) = reports
    assert report.weight > 0.99
    np.testing.assert_allclose(report.mean, [25, 12, 23.25, 0, 0, 0.75], atol=0.3)
    assert report.covariance.shape == (6, 6)
    np.testing.assert_allclose(report.covariance, report.covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(report.covariance).min() >= -1e-12
    (coast,) = tracker.step([], dt=0.5)
    assert report.track_id == coast.track_id
    assert coast.mean[2] == pytest.approx(report.mean[2] + report.mean[5] / 2, abs=0.08)
    assert 0 < coast.weight < report.weight


@pytest.mark.parametrize("name", POINT)
@pytest.mark.parametrize("radar", [None, RADAR])
def test_height_alone_disambiguates_two_targets(name, radar):
    tracker = spatial(name, radar)
    pair = [Detection(25, 12, z=10), Detection(25, 12, z=38)]
    for i in range(5):
        reports = tracker.step(pair if i % 2 == 0 else pair[::-1])
    assert [r.track_id for r in reports] == [1, 2]
    np.testing.assert_allclose([r.mean[2] for r in reports], [10, 38], atol=1.5)
    association = tracker.association.hit[:2]
    assert np.all(association.diagonal() > 0.99)
    assert association[0, 1] == association[1, 0] == 0


@pytest.mark.parametrize("name", POINT)
def test_radar_matrix_and_radians_match_across_azimuth_wrap(name):
    matrix, native = spatial(name, RADAR), spatial(name, RADAR)
    for angle in [179.9, -179.9, 179.85]:
        matrix.step_polar([[40], [angle], [-15]])
        native.step([RangeBearing(40, np.deg2rad(angle), np.deg2rad(-15))])
    (a,), (b,) = matrix.extract_states(), native.extract_states()
    assert a.track_id == b.track_id == 1
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.covariance, b.covariance)
    assert a.mean[2] < RADAR.position[2]
    matrix.step_polar(np.empty((3, 0)))
    assert matrix.association.hit.shape[1] == 0


def test_native_radar_and_inverse_jacobians_match_finite_differences():
    radar = Radar((8, 11, -2), range_std=0.6, bearing_std_deg=1.2, elevation_std_deg=2.1)
    observation = RangeBearing(
        51, 2.3, -0.5, vx=1, vy=2, vz=-3, score=0.6, appearance=(4, 3, 2, 1)
    )
    detection = radar.cartesian(observation)
    assert detection.score == 0.6 and detection.appearance == observation.appearance
    state = detection.initial_state()
    np.testing.assert_array_equal(state[3:], [1, 2, -3])
    np.testing.assert_allclose(polar(state[:3], radar), observation.coordinates)
    scan = Observations([detection], Model(dimensions=3), radar)
    assert scan.volume == pytest.approx(2 * np.pi**2 * radar.max_range)
    assert scan.gate(np.r_[radar.position, 0, 0, 25], np.eye(6)) is None
    assert scan.gate(np.array([8, 11, 50, 0, 0, 0]), np.eye(6)) is None

    def jacobian(f, x):
        steps = np.eye(3) * 1e-5
        return ((f(x + steps) - f(x - steps)) / 2e-5).T

    gate = scan.gate(state, np.eye(6))
    forward = jacobian(lambda p: polar(p, radar), state[:3])
    inverse = jacobian(radar.positions, np.array(observation.coordinates))
    np.testing.assert_allclose(gate.jacobian[:, :3], forward, atol=1e-8)
    np.testing.assert_allclose(gate.jacobian[:, 3:], 0)
    np.testing.assert_allclose(
        radar_covariance(state[:3], radar), inverse @ scan.noise @ inverse.T, atol=1e-8
    )


def test_vertical_process_noise_uses_same_acceleration_for_velocity_and_position():
    f, b = motion(0.5, 2.0, dimensions=3)
    np.testing.assert_allclose(f @ [1, 2, 3, 4, 5, 6], [3, 4.5, 6, 4, 5, 6])
    np.testing.assert_allclose(b @ [0, 0, -1], [0, 0, -0.25, 0, 0, -1])


@pytest.mark.parametrize("name", POINT)
def test_spatial_cartesian_likelihood_uses_cube_and_gaussian_volume(name):
    tracker = spatial(name)
    scan = Observations([Detection(1, 2, z=4)], tracker.model, None)
    assert scan.volume == 300**3
    mean = np.array([1, 2, 3, 0, 0, 0.0])
    state = State(mean, np.zeros((6, 6)), np.tile(mean, (4, 1)))
    gate = scan.gate(state.mean, state.covariance)
    choice = tracker.alternatives(state, scan, gate)
    assert choice.likelihood[0] == pytest.approx(np.exp(-0.5) / (2 * np.pi) ** 1.5)


@pytest.mark.parametrize("name", POINT)
def test_dimensions_checked_before_mutating_tracks(name):
    tracker = spatial(name)
    tracker.step([Detection(1, 2, z=3)])
    prior = tracker.tracks[0]
    with pytest.raises(ValueError):
        tracker.step([Detection(1, 2, z=3), Detection(1, 2)])
    assert tracker.tracks[0] is prior
    with pytest.raises(ValueError):
        make_filter(name).step([Detection(1, 2, z=3)])
    with pytest.raises(ValueError):
        make_filter(name, model=Model(), radar=RADAR)
    for wrong in (lambda t: t.step_polar([[10], [5]]), lambda t: t.step([RangeBearing(7, 0)])):
        with pytest.raises(ValueError):
            wrong(spatial(name, RADAR))


@pytest.mark.parametrize(
    "create",
    [
        lambda: Model(dimensions=4),
        lambda: Model(dimensions=3.0),
        lambda: Model(volume=0),
        lambda: Radar(position=(1, 2, np.inf)),
        lambda: Radar(elevation_std_deg=0),
        lambda: RangeBearing(20, 0, vz=1),
        lambda: RangeBearing(20, 0, np.pi / 2),
        lambda: RangeBearing(20, 0, np.nan),
        lambda: Detection(1, 2, vz=1),
        lambda: Detection(1, 2, z=np.nan),
        lambda: Detection(1, 2, z=3, vz=np.inf),
        lambda: make_filter("ett", radar=RADAR),
        lambda: make_filter("ett").step([Detection(2, 3, z=4)]),
    ],
)
def test_incompatible_inputs_rejected(create):
    with pytest.raises(ValueError):
        create()


def test_neural_model_consumes_full_motion_and_rejects_planar_weights():
    features = motion_features(np.array([[50, 4, 6, 2, -1, 3]]), np.eye(6)[None], [0.8], 0.5)
    assert features.shape == (1, 46)
    np.testing.assert_allclose(features[0, [2, 5, 8, 9]], [4.5 / 150, 1, 6 / 150, 0.8])
    np.testing.assert_allclose(features[0, 10:].reshape(6, 6), np.eye(6) / 4)
    planar = Path(ne_bp.__file__).with_name("weights.npz")
    with pytest.raises(ValueError, match="init_motion"):
        spatial("ne_bp", weights=planar)
    tracker = spatial("ne_bp")
    assert tracker.network.params["init_motion.fc1.weight"].shape[1] == 46
    tracker.step([Detection(10, 10, z=1, score=0.1), Detection(10, 10, z=1, score=0.9)])
    assert tracker.reliability[0] < 0.1 and tracker.reliability[1] > 0.9


def test_3d_can_override_default_message_budget():
    t = spatial("ne_bp", params=BPParameters(max_iterations=1))
    for _ in range(2):
        t.step([Detection(25, 12, z=15)])
    assert t.iterations == 2 and not t.converged
