"""Inputs, estimates and parameters shared by all BP trackers."""

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from math import cos, isfinite, pi

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Detection:
    """Measured Cartesian position in metres. Velocity initializes a new track only.

    Supply z and vz by keyword for 3D. The neural model accepts a detector
    score and an optional four-channel appearance descriptor. The classical
    filters use only the kinematics.
    """

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    score: float = 1.0
    appearance: tuple[float, ...] = ()
    _: KW_ONLY
    z: float | None = None
    vz: float = 0.0

    def __post_init__(self):
        if not all(map(isfinite, (*self.position, self.vx, self.vy, self.vz))):
            raise ValueError("Detection positions and velocities must be finite")
        if self.z is None and self.vz != 0:
            raise ValueError("A vertical velocity requires a z position")
        if not 0 <= self.score <= 1:
            raise ValueError("Detection score must be in [0, 1]")
        if len(self.appearance) not in (0, 4) or not all(map(isfinite, self.appearance)):
            raise ValueError("Expected an empty appearance or four finite values")
        object.__setattr__(self, "appearance", tuple(self.appearance))

    @property
    def position(self) -> tuple[float, ...]:
        return (self.x, self.y) if self.z is None else (self.x, self.y, self.z)

    def initial_state(self) -> np.ndarray:
        """World position followed by velocity in the same axis order."""
        velocity = (self.vx, self.vy) if self.z is None else (self.vx, self.vy, self.vz)
        return np.array((*self.position, *velocity), dtype=float)


@dataclass(frozen=True)
class RangeBearing:
    """Slant range in metres, azimuth and optional elevation in radians.

    Azimuth rotates from x toward y. Elevation is above horizontal. Velocities
    are Cartesian in world axes and used only to initialize a new track.
    """

    range_m: float
    bearing: float
    elevation: float | None = None
    _: KW_ONLY
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    score: float = 1.0
    appearance: tuple[float, ...] = ()

    def __post_init__(self):
        if not 0 < self.range_m < np.inf or not isfinite(self.bearing):
            raise ValueError("Range must be positive and both coordinates must be finite")
        if self.elevation is not None and not -pi / 2 < self.elevation < pi / 2:
            raise ValueError("Elevation must lie strictly between -pi/2 and pi/2")
        if self.range_m * cos(self.elevation or 0) <= 1e-10:
            raise ValueError("Azimuth is undefined on the radar axis")
        if self.elevation is None and self.vz != 0:
            raise ValueError("A vertical velocity requires elevation")
        if not all(map(isfinite, (self.vx, self.vy, self.vz))) or not 0 <= self.score <= 1:
            raise ValueError("Expected finite velocity and score in [0, 1]")
        if len(self.appearance) not in (0, 4) or not all(map(isfinite, self.appearance)):
            raise ValueError("Expected an empty appearance or four finite values")
        object.__setattr__(self, "appearance", tuple(self.appearance))

    @property
    def coordinates(self) -> tuple[float, ...]:
        if self.elevation is None:
            return self.range_m, self.bearing
        return self.range_m, self.bearing, self.elevation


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
    """A fixed radar with two or three position coordinates and independent errors."""

    position: tuple[float, ...] = (0.0, 0.0)
    max_range: float = 120.0
    range_std: float = 1.0
    bearing_std_deg: float = 1.0
    elevation_std_deg: float = 1.0

    def __post_init__(self):
        if self.dimensions not in (2, 3) or not all(map(isfinite, self.position)):
            raise ValueError("Radar position must be a finite pair or triple")
        object.__setattr__(self, "position", tuple(self.position))
        for value in (
            self.max_range,
            self.range_std,
            self.bearing_std_deg,
            self.elevation_std_deg,
        ):
            if not 0 < value < np.inf:
                raise ValueError(
                    "Radar range and standard deviations must be positive and finite"
                )

    @property
    def dimensions(self) -> int:
        return len(self.position)

    @property
    def std(self) -> np.ndarray:
        """Independent measurement errors in metres and radians."""
        angles = (self.bearing_std_deg, self.elevation_std_deg)[: self.dimensions - 1]
        return np.array([self.range_std, *np.deg2rad(angles)])

    def positions(self, measurements: ArrayLike) -> np.ndarray:
        """Invert rows of native measurements, including batches of noisy particles."""
        z = np.asarray(measurements, dtype=float)
        if not z.ndim or z.shape[-1] != self.dimensions:
            raise ValueError(
                "Range, azimuth and optional elevation must match radar dimensions"
            )
        radius, az = z[..., 0], z[..., 1]
        horizontal = radius if self.dimensions == 2 else radius * np.cos(z[..., 2])
        offsets = [horizontal * np.cos(az), horizontal * np.sin(az)]
        if self.dimensions == 3:
            offsets.append(radius * np.sin(z[..., 2]))
        return self.position + np.stack(offsets, axis=-1)

    def cartesian(self, observation: RangeBearing) -> Detection:
        p = self.positions(observation.coordinates)
        return Detection(
            p[0],
            p[1],
            observation.vx,
            observation.vy,
            observation.score,
            observation.appearance,
            z=p[2] if self.dimensions == 3 else None,
            vz=observation.vz,
        )

    def detections(self, measurements: ArrayLike) -> list[Detection]:
        """Convert range and angle rows in metres and degrees to world positions."""
        z = np.asarray(measurements, dtype=float)
        if (
            z.ndim != 2
            or z.shape[0] != self.dimensions
            or not np.isfinite(z).all()
            or np.any(z[0] <= 0)
        ):
            raise ValueError(
                f"Expected a finite {self.dimensions} × M array with positive ranges"
            )
        return [self.cartesian(RangeBearing(row[0], *np.deg2rad(row[1:]))) for row in z.T]


def world_detections(
    detections: Sequence[Observation],
    radar: Radar | None,
    dimensions: int = 2,
) -> list[Detection]:
    """Express a scan in world coordinates before proposing birth states."""
    if radar is not None and radar.dimensions != dimensions:
        raise ValueError(f"{dimensions}D tracking requires a matching radar position")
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
        if len(observation.position) != dimensions:
            raise ValueError(f"{dimensions}D tracking requires matching detection coordinates")
        result.append(observation)
    return result


@dataclass(frozen=True)
class Model:
    """Constant velocity with a random acceleration held over each transition.

    Birth and clutter rates are counts per scan. Both are uniform in the same
    sensor domain. Cartesian clutter uses area (m²) or volume (m³). Radar
    clutter uses uniform range and angle coordinates.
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
    dimensions: int = 2
    volume: float = 27_000_000.0

    def __post_init__(self):
        if type(self.dimensions) is not int or self.dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if not 0 <= self.detection_probability < 1:
            raise ValueError("detection_probability must be in [0, 1)")
        if not 0 <= self.survival_probability <= 1:
            raise ValueError("survival_probability must be in [0, 1]")
        if not self.gate > 0:
            raise ValueError("gate must be positive")
        for name in ("clutter_rate", "area", "volume", "velocity_std", "measurement_std"):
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

    @classmethod
    def for_dimensions(cls, dimensions: int) -> "BPParameters":
        """Dense crossings may need more passes at the lower 3D clutter density."""
        if type(dimensions) is not int or dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        return cls(max_iterations=10_000) if dimensions == 3 else cls()

    def __post_init__(self):
        if not 0 <= self.existence_threshold <= self.extraction_threshold <= 1:
            raise ValueError("Expected 0 <= existence_threshold <= extraction_threshold <= 1")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not 0 < self.tolerance < np.inf:
            raise ValueError("tolerance must be positive and finite")


@dataclass(frozen=True)
class ExtendedEstimate(Estimate):
    """Five-state ETT posterior. The extent factor A satisfies A Aᵀ = E."""

    extent: np.ndarray
    extent_covariance: np.ndarray
    degrees_of_freedom: float


@dataclass(frozen=True)
class ExtendedModel:
    """Single-sensor ETT priors and resolution-dependent return count model."""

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
