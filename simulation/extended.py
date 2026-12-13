"""Two extended objects seen by one fixed radar. No prior clustering."""

import numpy as np

from bp_filters.filters.ett_d import DEFAULT_RADAR
from bp_filters.model import ExtendedModel, Radar, RangeBearing
from bp_filters.util.extent import expected_returns, turn
from bp_filters.util.kinematics import polar

from .scenarios import Scan


def generate_extended(
    scans: int,
    seed: int,
    model: ExtendedModel,
    radar: Radar = DEFAULT_RADAR,
    *,
    clutter_rate: float | None = None,
) -> list[Scan]:
    """Poisson counts, elliptical scatter and independent range and bearing noise."""
    if type(scans) is not int or scans < 1:
        raise ValueError("scans must be a positive integer")
    rate = model.clutter_rate if clutter_rate is None else clutter_rate
    if not 0 <= rate < np.inf:
        raise ValueError("clutter_rate must be nonnegative and finite")
    scatter, noise, clutter_rng, shuffle = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    )
    # Two coordinated turns. The ellipse's longer axis follows the heading.
    states = np.array([[76.0, -30.0, 1.2, 1.25, 0.023], [85.0, 31.0, -1.95, 1.15, -0.024]])
    states[:, :2] += radar.position
    frames = []
    for _ in range(scans):
        extent, observations = [], []
        for state in states:
            angle = state[2]
            c, s = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -s], [s, c]])
            shape = (rotation * [4.5, 1.6]) @ rotation.T
            extent.append(shape)
            count = scatter.poisson(expected_returns(state[:2], shape, model, radar))
            points = scatter.multivariate_normal(state[:2], shape, count)
            readings = polar(points, radar)
            readings += noise.normal(size=readings.shape) * [
                radar.range_std,
                np.deg2rad(radar.bearing_std_deg),
            ]
            readings[:, 1] = (readings[:, 1] + np.pi) % (2 * np.pi) - np.pi
            observations.append(readings[readings[:, 0] > 0])

        false = clutter_rng.random((clutter_rng.poisson(rate), 2))
        clutter = np.column_stack(
            (radar.max_range * np.sqrt(false[:, 0]), 2 * np.pi * false[:, 1] - np.pi)
        )
        observed = np.vstack(observations)
        measurements = np.vstack((observed, clutter))
        shuffle.shuffle(measurements)
        detections = tuple(RangeBearing(r, theta) for r, theta in measurements)
        in_view = np.linalg.norm(states[:, :2] - radar.position, axis=1) <= radar.max_range
        frames.append(
            Scan(
                states[in_view],
                observed,
                clutter,
                measurements,
                detections,
                np.asarray(extent)[in_view],
            )
        )
        states = np.array([turn(state, 1.0)[0] for state in states])
    return frames
