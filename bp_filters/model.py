"""Inputs, estimates and parameters shared by all BP trackers."""

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Detection:
    """Measured Cartesian position in metres. Velocity initializes a new track only.

    The neural model also accepts a detector score and an optional four-channel
    appearance descriptor. The classical filters use only the kinematics.
    """

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    score: float = 1.0
    appearance: tuple[float, ...] = ()

    def __post_init__(self):
        if not all(map(isfinite, (self.x, self.y, self.vx, self.vy))):
            raise ValueError("Detection positions and velocities must be finite")
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")
        if len(self.appearance) not in (0, 4) or not all(map(isfinite, self.appearance)):
            raise ValueError("Expected an empty appearance or four finite values")
        object.__setattr__(self, "appearance", tuple(self.appearance))

    def initial_state(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=float)


@dataclass(frozen=True)
class RangeBearing:
    """Native observation in metres and radians, counterclockwise from the x axis."""

    range_m: float
    bearing: float
    _: KW_ONLY
    vx: float = 0.0
    vy: float = 0.0
    score: float = 1.0
    appearance: tuple[float, ...] = ()

    def __post_init__(self):
        if not 0 < self.range_m < np.inf or not isfinite(self.bearing):
            raise ValueError("Range must be positive and both coordinates must be finite")
        if not all(map(isfinite, (self.vx, self.vy))) or not 0 <= self.score <= 1:
            raise ValueError("Expected finite velocity and score in [0, 1]")
        if len(self.appearance) not in (0, 4) or not all(map(isfinite, self.appearance)):
            raise ValueError("Expected an empty appearance or four finite values")
        object.__setattr__(self, "appearance", tuple(self.appearance))

    @property
    def coordinates(self) -> tuple[float, float]:
        return self.range_m, self.bearing


Observation = Detection | RangeBearing


@dataclass(frozen=True)
class Estimate:
    """A labeled posterior. Weight is the probability that the target exists."""

    track_id: int
    mean: np.ndarray
    weight: float
    covariance: np.ndarray


@dataclass(frozen=True)
class Radar:
    """A fixed sensor with independent Gaussian range (m) and bearing (degrees) errors."""

    position: tuple[float, float] = (0.0, 0.0)
    max_range: float = 120.0
    range_std: float = 1.0
    bearing_std_deg: float = 1.0

    def __post_init__(self):
        if len(self.position) != 2 or not all(map(isfinite, self.position)):
            raise ValueError("Radar position must be a finite pair")
        object.__setattr__(self, "position", tuple(self.position))
        for value in (self.max_range, self.range_std, self.bearing_std_deg):
            if not 0 < value < np.inf:
                raise ValueError(
                    "Radar range and standard deviations must be positive and finite"
                )

    def cartesian(self, observation: RangeBearing) -> Detection:
        return Detection(
            self.position[0] + observation.range_m * np.cos(observation.bearing),
            self.position[1] + observation.range_m * np.sin(observation.bearing),
            observation.vx,
            observation.vy,
            observation.score,
            observation.appearance,
        )

    def detections(self, measurements: ArrayLike) -> list[Detection]:
        """Convert a 2 × M array of ranges and bearings in degrees to world coordinates."""
        z = np.asarray(measurements, dtype=float)
        if z.ndim != 2 or z.shape[0] != 2 or not np.isfinite(z).all() or np.any(z[0] <= 0):
            raise ValueError("Expected a finite 2 × M array with positive ranges")
        angle = np.deg2rad(z[1])
        x = self.position[0] + z[0] * np.cos(angle)
        y = self.position[1] + z[0] * np.sin(angle)
        return [Detection(a, b) for a, b in zip(x, y, strict=True)]


def world_detections(detections: Sequence[Observation], radar: Radar | None) -> list[Detection]:
    """Express a scan in world coordinates before proposing birth states."""
    result = []
    for observation in detections:
        if isinstance(observation, RangeBearing):
            if radar is None:
                raise ValueError(
                    "RangeBearing requires a tracker constructed with radar=Radar(...)"
                )
            observation = radar.cartesian(observation)
        if not isinstance(observation, Detection):
            raise TypeError("Expected Detection or RangeBearing instances")
        result.append(observation)
    return result


@dataclass(frozen=True)
class Model:
    """Constant velocity with a random acceleration held over each transition.

    Birth and clutter rates are counts per scan. Both are uniform in the same
    observation domain, a Cartesian area (m²) or a radar's range-bearing window.
    """

    detection_probability: float = 0.9
    survival_probability: float = 0.99
    clutter_rate: float = 10.0
    initial_birth_rate: float = 1.0
    birth_rate: float = 0.05
    area: float = 90_000.0
    measurement_std: float = 1.0
    acceleration_std: float = 0.1
    velocity_std: float = 1.5
    gate: float = 25.0

    def __post_init__(self):
        if not 0 <= self.detection_probability < 1:
            raise ValueError("detection_probability must be in [0, 1)")
        if not 0 <= self.survival_probability <= 1:
            raise ValueError("survival_probability must be in [0, 1]")
        if not self.gate > 0:
            raise ValueError("gate must be positive")
        for name in ("clutter_rate", "area", "velocity_std", "measurement_std"):
            if not 0 < getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("acceleration_std", "birth_rate", "initial_birth_rate"):
            if not 0 <= getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be nonnegative and finite")


@dataclass(frozen=True)
class BPParameters:
    """Pruning, extraction and message-passing controls."""

    existence_threshold: float = 1e-4
    extraction_threshold: float = 0.5
    max_iterations: int = 1000
    tolerance: float = 1e-8

    def __post_init__(self):
        if not 0 <= self.existence_threshold <= self.extraction_threshold <= 1:
            raise ValueError("Expected 0 <= existence_threshold <= extraction_threshold <= 1")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not 0 < self.tolerance < np.inf:
            raise ValueError("tolerance must be positive and finite")


@dataclass(frozen=True)
class ExtendedEstimate(Estimate):
    """Five-state ETT-D posterior. The extent factor A satisfies A Aᵀ = E."""

    extent: np.ndarray
    extent_covariance: np.ndarray
    degrees_of_freedom: float


@dataclass(frozen=True)
class ExtendedModel:
    """Single-sensor ETT-D priors and resolution-dependent return count model."""

    survival_probability: float = 0.95
    clutter_rate: float = 15.0
    birth_rate: float = 0.01
    acceleration_std: float = 0.1
    turn_acceleration_std: float = 0.005
    birth_variance: tuple[float, float, float] = (np.pi**2, 100.0, 0.25)
    initial_extent: tuple[tuple[float, float], tuple[float, float]] = ((3.0, 0.0), (0.0, 3.0))
    degrees_of_freedom: float = 10.0
    # Resolution-cell area at distance r is c * wavelength * max(r, min_range)
    # divided by twice the bandwidth times the combined aperture.
    bandwidth: float = 1e8
    wavelength: float = 0.01
    aperture: float = 1.0
    min_range: float = 30.0
    cell_detection_probability: float = 0.9
    footprint_scale: float = 1.0
    min_expected_returns: float = 1.0

    def __post_init__(self):
        if (
            not 0 <= self.survival_probability <= 1
            or not 0 <= self.cell_detection_probability <= 1
        ):
            raise ValueError("Survival and cell detection probabilities must be in [0, 1]")
        if not 6 < self.degrees_of_freedom < np.inf:
            raise ValueError("The inverse-Wishart mean requires degrees_of_freedom > 6")
        for name in (
            "clutter_rate",
            "birth_rate",
            "bandwidth",
            "wavelength",
            "aperture",
            "min_range",
            "footprint_scale",
        ):
            if not 0 < getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("acceleration_std", "turn_acceleration_std", "min_expected_returns"):
            if not 0 <= getattr(self, name) < np.inf:
                raise ValueError(f"{name} must be nonnegative and finite")
        if len(self.birth_variance) != 3 or not all(
            0 < v < np.inf for v in self.birth_variance
        ):
            raise ValueError(
                "Expected three positive birth variances for heading, speed and turn rate"
            )
        extent = np.asarray(self.initial_extent, dtype=float)
        if (
            extent.shape != (2, 2)
            or not np.isfinite(extent).all()
            or not np.array_equal(extent, extent.T)
            or np.linalg.eigvalsh(extent)[0] <= 0
        ):
            raise ValueError("initial_extent must be symmetric and positive definite")
        object.__setattr__(self, "initial_extent", tuple(map(tuple, extent)))
        object.__setattr__(self, "birth_variance", tuple(self.birth_variance))
