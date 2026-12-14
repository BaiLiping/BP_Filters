"""Shared motion and observation geometry. All internal angles are in radians."""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.association import mahalanobis_squared
from bayesian_filter.filters import symmetric as symmetric
from bayesian_filter.measurement import innovation, spherical
from bayesian_filter.motion import ConstantVelocity

from ..model import Detection, Model, Radar


def motion(
    dt: float, acceleration_std: float, dimensions: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Return F and a rectangular factor B of Q = B Bᵀ."""
    model = ConstantVelocity(dimensions, acceleration_std)
    return model.matrix(dt), model.noise_factor(dt)


def polar(position: np.ndarray, radar: Radar) -> np.ndarray:
    """Range and azimuth, with elevation above the horizontal in 3D."""
    values, _, _ = spherical(position - radar.position, derivatives=False)
    return values


def radar_covariance(position: np.ndarray, radar: Radar) -> np.ndarray:
    """Propagate independent measurement errors through the inverse Jacobian."""
    radius, angle, *elevation = polar(position, radar)
    c, s = np.cos(angle), np.sin(angle)
    if not elevation:
        rotation = np.array([[c, -s], [s, c]])
        scales = [1, radius]
    else:
        ce, se = np.cos(elevation[0]), np.sin(elevation[0])
        rotation = np.array([[c * ce, -s, -c * se], [s * ce, c, -s * se], [se, 0, ce]])
        scales = [1, radius * ce, radius]
    variance = (radar.std * scales) ** 2
    return (rotation * variance) @ rotation.T


@dataclass(frozen=True)
class Gate:
    indices: np.ndarray
    innovation: np.ndarray
    jacobian: np.ndarray
    covariance: np.ndarray
    distance_sq: np.ndarray


class Observations:
    """A scan expressed in the coordinates in which the noise is Gaussian."""

    def __init__(self, detections: list[Detection], model: Model, radar: Radar | None):
        self.detections = detections
        self.model = model
        self.radar = radar
        d = model.dimensions
        if radar is not None and radar.dimensions != d:
            raise ValueError("Radar position must match model dimensions")
        position = np.array([hit.position for hit in detections], dtype=float).reshape(
            len(detections), d
        )
        if radar is None:
            self.values = position
            self.std = np.full(d, model.measurement_std)
            self.volume = model.area if d == 2 else model.volume
        else:
            horizontal = position[:, :2] - radar.position[:2]
            if np.any(np.linalg.norm(horizontal, axis=1) <= 1e-10):
                raise ValueError("A bearing is undefined on the radar axis")
            self.values = polar(position, radar)
            self.std = radar.std
            self.volume = 2 * np.pi ** (d - 1) * radar.max_range
        self.noise = np.diag(self.std**2)

    def prior_covariance(self, index: int) -> np.ndarray:
        d = self.model.dimensions
        covariance = np.eye(2 * d) * self.model.velocity_std**2
        if self.radar is None:
            covariance[:d, :d] = self.noise
        else:
            position = np.array(self.detections[index].position)
            covariance[:d, :d] = radar_covariance(position, self.radar)
        return covariance

    def residual(self, z: np.ndarray, position: np.ndarray) -> np.ndarray:
        if self.radar is None:
            return z - position
        return innovation(z, polar(position, self.radar))

    def gate(self, mean: np.ndarray, covariance: np.ndarray) -> Gate | None:
        """Return None outside the field of view, where a miss carries no evidence."""
        d = self.model.dimensions
        h = np.eye(d, 2 * d)
        if self.radar is not None:
            diff = mean[:d] - self.radar.position
            values, jacobian, valid = spherical(diff)
            if not valid or np.linalg.norm(diff[:2]) < 1e-9 or values[0] > self.radar.max_range:
                return None
            h[:, :d] = jacobian
        innovation = self.residual(self.values, mean[:d])
        s = h @ covariance @ h.T + self.noise
        distance_sq = mahalanobis_squared(innovation, s)
        indices = np.flatnonzero(distance_sq <= self.model.gate)
        return Gate(indices, innovation[indices], h, s, distance_sq[indices])
