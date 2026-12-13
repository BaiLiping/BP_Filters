"""Shared motion and observation geometry. All internal angles are in radians."""

from dataclasses import dataclass

import numpy as np

from ..model import Detection, Model, Radar


def motion(dt: float, acceleration_std: float) -> tuple[np.ndarray, np.ndarray]:
    """Return F and a rectangular factor B of Q = B Bᵀ."""
    if not 0 < dt < np.inf:
        raise ValueError("dt must be positive and finite")
    transition = np.eye(4)
    transition[:2, 2:] = dt * np.eye(2)
    gain = np.vstack((0.5 * dt**2 * np.eye(2), dt * np.eye(2)))
    return transition, acceleration_std * gain


def symmetric(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) / 2


def polar(xy: np.ndarray, radar: Radar) -> np.ndarray:
    delta = xy - radar.position
    return np.stack(
        (np.linalg.norm(delta, axis=-1), np.arctan2(delta[..., 1], delta[..., 0])), axis=-1
    )


def radar_covariance(xy: np.ndarray, radar: Radar) -> np.ndarray:
    """Linearize the inverse observation model at the measured position."""
    radius, angle = polar(xy, radar)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    variance = np.array([radar.range_std, radius * np.deg2rad(radar.bearing_std_deg)]) ** 2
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
        xy = np.array([(d.x, d.y) for d in detections], dtype=float).reshape(-1, 2)
        if radar is None:
            self.values = xy
            self.std = np.full(2, model.measurement_std)
            self.volume = model.area
        else:
            self.values = polar(xy, radar)
            if np.any(self.values[:, 0] == 0):
                raise ValueError("A bearing is undefined at the radar position")
            self.std = np.array([radar.range_std, np.deg2rad(radar.bearing_std_deg)])
            self.volume = 2 * np.pi * radar.max_range
        self.noise = np.diag(self.std**2)

    def prior_covariance(self, index: int) -> np.ndarray:
        covariance = np.eye(4) * self.model.velocity_std**2
        if self.radar is None:
            covariance[:2, :2] = self.noise
        else:
            d = self.detections[index]
            covariance[:2, :2] = radar_covariance(np.array([d.x, d.y]), self.radar)
        return covariance

    def residual(self, z: np.ndarray, xy: np.ndarray) -> np.ndarray:
        if self.radar is None:
            return z - xy
        delta = z - polar(xy, self.radar)
        delta[..., 1] = (delta[..., 1] + np.pi) % (2 * np.pi) - np.pi
        return delta

    def gate(self, mean: np.ndarray, covariance: np.ndarray) -> Gate | None:
        """Return None outside the field of view, where a miss carries no evidence."""
        h = np.eye(2, 4)
        if self.radar is not None:
            diff = mean[:2] - self.radar.position
            r = np.linalg.norm(diff)
            if r < 1e-9 or r > self.radar.max_range:
                return None
            h[0, :2] = diff / r
            h[1, :2] = np.array([-diff[1], diff[0]]) / r**2
        innovation = self.residual(self.values, mean[:2])
        s = h @ covariance @ h.T + self.noise
        whitened = np.linalg.solve(np.linalg.cholesky(s), innovation.T)
        distance_sq = np.sum(whitened**2, axis=0)
        indices = np.flatnonzero(distance_sq <= self.model.gate)
        return Gate(indices, innovation[indices], h, s, distance_sq[indices])
