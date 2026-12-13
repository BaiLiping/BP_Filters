"""Shared motion and observation geometry. All internal angles are in radians."""

from dataclasses import dataclass

import numpy as np

from ..model import Detection, Model, Radar


def motion(
    dt: float, acceleration_std: float, dimensions: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Return F and a rectangular factor B of Q = B Bᵀ."""
    if not 0 < dt < np.inf:
        raise ValueError("dt must be positive and finite")
    if type(dimensions) is not int or dimensions not in (2, 3):
        raise ValueError("dimensions must be 2 or 3")
    axes = np.eye(dimensions)
    transition = np.eye(2 * dimensions)
    transition[:dimensions, dimensions:] = dt * axes
    gain = np.vstack((0.5 * dt**2 * axes, dt * axes))
    return transition, acceleration_std * gain


def symmetric(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) / 2


def polar(position: np.ndarray, radar: Radar) -> np.ndarray:
    """Range and azimuth, with elevation above the horizontal in 3D."""
    delta = position - radar.position
    x, y = delta[..., 0], delta[..., 1]
    values = [np.linalg.norm(delta, axis=-1), np.arctan2(y, x)]
    if radar.dimensions == 3:
        values.append(np.arctan2(delta[..., 2], np.hypot(x, y)))
    return np.stack(values, axis=-1)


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
        delta = z - polar(position, self.radar)
        delta[..., 1] = (delta[..., 1] + np.pi) % (2 * np.pi) - np.pi
        return delta

    def gate(self, mean: np.ndarray, covariance: np.ndarray) -> Gate | None:
        """Return None outside the field of view, where a miss carries no evidence."""
        d = self.model.dimensions
        h = np.eye(d, 2 * d)
        if self.radar is not None:
            diff = mean[:d] - self.radar.position
            r = np.linalg.norm(diff)
            rho = np.linalg.norm(diff[:2])
            if rho < 1e-9 or r > self.radar.max_range:
                return None
            h[0, :d] = diff / r
            x, y = diff[:2]
            h[1, :2] = np.array([-y, x]) / rho**2
            if d == 3:
                z = diff[2]
                h[2, :3] = np.array([-x * z / rho, -y * z / rho, rho]) / r**2
        innovation = self.residual(self.values, mean[:d])
        s = h @ covariance @ h.T + self.noise
        whitened = np.linalg.solve(np.linalg.cholesky(s), innovation.T)
        distance_sq = np.sum(whitened**2, axis=0)
        indices = np.flatnonzero(distance_sq <= self.model.gate)
        return Gate(indices, innovation[indices], h, s, distance_sq[indices])
