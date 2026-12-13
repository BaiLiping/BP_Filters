"""Synthetic point targets moving in 2D or 3D, observed once per second."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bp_filters.model import Detection, Observation, Radar, RangeBearing
from bp_filters.util.kinematics import polar

SCENARIOS = (
    "separated",
    "crossing",
    "varying",
    "crossing-varying",
    "proximity",
    "multiple-changes",
)

# The first scan follows one motion step from these initial conditions.
_SEPARATED = np.array(
    [
        [230, 220, -1.3, -0.5],
        [250, 250, -0.5, -1.3],
        [100, 100, 0.7, 0.5],
        [100, 250, 0.5, -0.8],
    ]
)
_PROXIMITY = np.array(
    [
        [10, 10, 1.3, 1.5],
        [12, 17, 1.5, 1.3],
        [8, 15, 1.7, 1.5],
        [20, 15, 1.5, 1.8],
    ]
)


@dataclass(frozen=True)
class Scan:
    """One simulation frame. Only the shuffled measurements go to the tracker.

    Truth holds position followed by velocity for each point target or
    [x, y, heading, speed, turn_rate] for each extended target. Observations
    use Cartesian coordinates (m) or range (m) and one or two angles (rad).
    Only extended targets have extents.
    """

    truth: NDArray[np.float64]
    observations: NDArray[np.float64]
    clutter: NDArray[np.float64]
    measurements: NDArray[np.float64]
    detections: tuple[Observation, ...]
    extents: NDArray[np.float64] | None = None


def _change_targets(
    states: NDArray[np.float64],
    scenario: str,
    offset: int,
    signatures: np.random.Generator,
    dimensions: int,
) -> NDArray[np.float64]:
    """Apply the original birth and disappearance schedules before sensing.

    Offsets count from frame zero in the varying scene and from the midpoint
    in the crossing scenes. Negative offsets are visited in reverse time.
    """

    def entrant(x, y, v):
        if dimensions == 3:
            return np.r_[x, y, x, v, v, v, signatures.normal(size=4)]
        return np.r_[x, y, v, v, signatures.normal(size=4)]

    if scenario in ("varying", "crossing-varying"):
        distance = abs(offset)
        if scenario == "crossing-varying" and distance > 120:
            return states
        if distance in (30, 90, 150, 210):
            return states[1:]
        births = {60: 10, 120: 30, 180: 50, 240: 70, 270: 90}
        if distance in births:
            x = births[distance]
            # Move into the scene when propagating away from the midpoint.
            velocity = -1 if offset < 0 else 1
            return np.vstack((states, entrant(x, x, velocity)))

    if scenario == "multiple-changes":
        # Replacing two targets tests track continuity even when the count
        # stays constant. The last two events also change the count.
        if offset in (-20, -40, -60, -80):
            y = 20 if offset == -80 else 50
            return np.vstack((states[2:], entrant(10, 10, -1), entrant(20, y, -1)))
        if offset in (20, 40):
            return np.vstack((states[2:], entrant(250, 250, -1), entrant(200, 250, -1)))
        if offset == 60:
            return states[1:]
        if offset == 80:
            return np.vstack((states, entrant(30, 30, 1)))
    return states


def _trajectory(
    scenario: str,
    scans: int,
    acceleration_std: float,
    rng: np.random.Generator,
    signatures: np.random.Generator,
    dimensions: int,
) -> list[NDArray[np.float64]]:
    """Simulate one-second intervals with independent acceleration on each axis."""
    d = dimensions

    def propagate(states: NDArray[np.float64], offsets: range) -> list[NDArray[np.float64]]:
        frames = []
        dt = offsets.step
        for offset in offsets:
            # One acceleration draw drives both position and velocity. The
            # average velocity gives the displacement for either sign of dt.
            acceleration = rng.normal(0.0, acceleration_std, (len(states), d))
            velocity = states[:, d : 2 * d] + dt * acceleration
            position = states[:, :d] + dt * (states[:, d : 2 * d] + velocity) / 2
            states = _change_targets(
                np.column_stack((position, velocity, states[:, 2 * d :])),
                scenario,
                offset,
                signatures,
                d,
            )
            frames.append(states)
        return frames

    initial = _PROXIMITY if scenario == "proximity" else _SEPARATED
    if d == 3:
        if scenario == "proximity":
            z, vz = [15, 19, 12, 14], [1.4, 1.6, 1.5, 1.7]
        else:
            z, vz = [220, 100, 80, 190], [-0.8, 0.6, 1.0, -0.5]
        initial = np.column_stack((initial[:, :2], z, initial[:, 2:], vz))
    # Carry independent latent sensor signatures through births and deaths.
    initial = np.column_stack((initial, signatures.normal(size=(len(initial), 4))))
    if scenario in ("separated", "varying", "proximity"):
        return propagate(initial, range(scans))

    # Anchor the encounter exactly. Generate the past with dt = -1 so that
    # velocities point in the direction of travel throughout the crossing.
    middle = scans // 2
    encounter = initial.copy()
    encounter[:, :d] = 150.0
    if scenario == "multiple-changes":
        encounter[:, :2] = [[155, 155], [150, 150], [140, 140], [145, 145]]
    before = propagate(encounter, range(-1, -middle - 1, -1))
    after = propagate(encounter, range(1, scans - middle))
    return [*reversed(before), encounter, *after]


def generate_scenario(
    scenario: str,
    scans: int = 101,
    seed: int = 0,
    *,
    clutter_rate: float = 10.0,
    detection_probability: float = 0.9,
    acceleration_std: float = 0.1,
    measurement_std: float = 1.0,
    features: bool = False,
    radar: Radar | None = None,
    dimensions: int = 2,
) -> list[Scan]:
    """Create a reproducible sequence of truth and point measurements.

    Each target produces at most one observation per scan. Clutter has a
    Poisson count with mean `clutter_rate` and uniform positions in a square
    or cube of side 300 m, or uniform range and angles in the radar window.
    Changing sensor settings leaves the simulated target paths unchanged.
    For crossing scenarios the encounter is at zero-based frame `scans // 2`.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from {', '.join(SCENARIOS)}.")
    if type(dimensions) is not int or dimensions not in (2, 3):
        raise ValueError("dimensions must be 2 or 3")
    if radar is not None and radar.dimensions != dimensions:
        raise ValueError("Radar position must match scenario dimensions")
    if not isinstance(scans, (int, np.integer)) or isinstance(scans, bool) or scans < 1:
        raise ValueError("scans must be a positive integer")
    if not 0 <= detection_probability <= 1:
        raise ValueError("detection_probability must be between 0 and 1")
    for name, value in (
        ("clutter_rate", clutter_rate),
        ("acceleration_std", acceleration_std),
        ("measurement_std", measurement_std),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    # Independent streams keep comparisons paired, even if a different
    # clutter rate or detection probability changes the number of draws.
    motion, detection, noise, clutter_rng, shuffle, signatures, extras = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(7)
    )
    d = dimensions
    frames = []
    for target in _trajectory(scenario, int(scans), acceleration_std, motion, signatures, d):
        if radar is not None:
            target = target[polar(target[:, :d], radar)[:, 0] <= radar.max_range]
        truth = target[:, : 2 * d].copy()
        detected = detection.random(len(truth)) < detection_probability
        num_false = clutter_rng.poisson(clutter_rate)
        if radar is None:
            positions = truth[:, :d] + noise.normal(0.0, measurement_std, (len(truth), d))
            clutter = clutter_rng.uniform(0.0, 300.0, (num_false, d))
        else:
            positions = polar(truth[:, :d], radar)
            positions[:, 1] = (positions[:, 1] + np.pi) % (2 * np.pi) - np.pi
            positions += noise.normal(0.0, radar.std, positions.shape)
            positions[:, 1] = (positions[:, 1] + np.pi) % (2 * np.pi) - np.pi
            detected &= positions[:, 0] > 0
            if d == 3:
                detected &= np.abs(positions[:, 2]) < np.pi / 2
            low = [0, -np.pi, -np.pi / 2][:d]
            high = [radar.max_range, np.pi, np.pi / 2][:d]
            clutter = clutter_rng.uniform(low, high, (num_false, d))
        observations = positions[detected]
        measurements = np.vstack((observations, clutter))
        order = shuffle.permutation(len(measurements))
        if features:
            scores = np.r_[extras.beta(5, 2, len(observations)), extras.beta(2, 5, num_false)]
            appearance = np.vstack(
                (target[detected, 2 * d :], extras.normal(size=(num_false, 4)))
            )
            appearance += extras.normal(0, 0.18, appearance.shape)
        detections = []
        for j in order:
            row = measurements[j]
            metadata = dict(score=scores[j], appearance=appearance[j]) if features else {}
            if radar is not None:
                detections.append(RangeBearing(*row, **metadata))
            else:
                detections.append(Detection(*row[:2], z=row[2] if d == 3 else None, **metadata))
        frames.append(
            Scan(truth, observations, clutter, measurements[order], tuple(detections))
        )
    return frames


def to_xy(polar_points: np.ndarray, radar: Radar) -> np.ndarray:
    return radar.positions(polar_points)[:, :2]
