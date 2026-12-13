"""Coordinated-turn kinematics, radar visibility and random-matrix updates for ETT-D."""

from math import cos, pi, sin, sqrt

import numpy as np

from ..model import ExtendedModel, Radar
from .kinematics import symmetric


def wrap(angle: float) -> float:
    return pi - (pi - angle) % (2 * pi)


def turn(state: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Constant turn rate and speed. Return the new state and its Jacobian."""
    _, _, heading, speed, omega = state
    end = heading + dt * omega
    direction = np.array([cos(heading), sin(heading)])
    normal = np.array([-sin(heading), cos(heading)])
    if abs(omega) < 1e-4:
        derivative = 0.5 * dt**2 * normal
        displacement = dt * direction + omega * derivative
    else:
        displacement = (normal - np.array([-sin(end), cos(end)])) / omega
        derivative = (dt * np.array([cos(end), sin(end)]) - displacement) / omega
    mean = state.copy()
    mean[:2] += speed * displacement
    mean[2] = wrap(end)
    jacobian = np.eye(5)
    jacobian[:2, 2] = speed * np.array([-displacement[1], displacement[0]])
    jacobian[:2, 3] = displacement
    jacobian[:2, 4] = speed * derivative
    jacobian[2, 4] = dt
    return mean, jacobian


def matrix_root(matrix: np.ndarray, *, inverse: bool = False) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * values ** (-0.5 if inverse else 0.5)) @ vectors.T


def visible_area(footprint: np.ndarray, offset: np.ndarray, radius: float) -> float:
    """Intersect the footprint ellipse with the sensor disk by radial quadrature."""
    area = pi * sqrt(np.linalg.det(footprint))
    distance = np.linalg.norm(offset)
    bound = sqrt(np.linalg.eigvalsh(footprint)[-1])
    if distance + bound <= radius:
        return area
    if distance >= radius + bound:
        return 0.0

    # Along each ray, integrate r dr over the interval common to both shapes.
    angles = np.linspace(0, 2 * pi, 2048, endpoint=False)
    rays = np.array([np.cos(angles), np.sin(angles)])
    limit = 1 / np.sqrt(np.sum(rays * (np.linalg.inv(footprint) @ rays), axis=0))
    projection = offset @ rays
    half = np.sqrt(np.maximum(0, radius**2 - distance**2 + projection**2))
    lower = np.maximum(0, projection - half)
    upper = np.minimum(limit, projection + half)
    integral = pi * np.mean(np.where(upper > lower, upper**2 - lower**2, 0.0))
    return min(area, pi * radius**2, integral)


def expected_returns(
    xy: np.ndarray, extent: np.ndarray, model: ExtendedModel, radar: Radar
) -> float:
    """Poisson rate from the visible footprint and the resolution cell area."""
    offset = radar.position - xy
    visible = visible_area(model.footprint_scale * extent, offset, radar.max_range)
    distance = max(model.min_range, np.linalg.norm(offset))
    cell = 299_792_458 * model.wavelength * distance / (2 * model.bandwidth * model.aperture)
    return model.cell_detection_probability * visible / cell


def update_extent(
    mean: np.ndarray,
    covariance: np.ndarray,
    extent: np.ndarray,
    dof: float,
    spread: np.ndarray,
    points: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Soft Gaussian/inverse-Wishart update from a centroid and weighted scatter."""
    keep = weights > 1e-6
    if not keep.any():
        return mean, covariance, extent, dof
    w, z = weights[keep], points[keep]
    total = w.sum()
    centroid = w @ z / total
    centered = z - centroid
    scatter = (centered.T * w) @ centered
    detected = 1 - np.prod(1 - w)
    noise = spread * (detected / total)
    innovation = centroid - mean[:2]
    s = covariance[:2, :2] + noise
    gain = np.linalg.solve(s, covariance[:2]).T
    shift = gain @ innovation
    residual = np.eye(5)
    residual[:, :2] -= gain
    conditional = residual @ covariance @ residual.T + gain @ noise @ gain.T
    posterior = mean + detected * shift
    posterior[2] = wrap(posterior[2])
    cov = (1 - detected) * covariance + detected * conditional
    cov += detected * (1 - detected) * np.outer(shift, shift)

    # In 2D the inverse-Wishart scale is (nu - 6) times the mean extent.
    root = matrix_root(extent)
    transform = root @ matrix_root(spread, inverse=True)
    displacement = root @ matrix_root(s, inverse=True) @ innovation
    scale = (dof - 6) * extent + transform @ scatter @ transform.T
    scale += (w @ w / total) * np.outer(displacement, displacement)
    return posterior, symmetric(cov), symmetric(scale) / (dof + total - 6), dof + total
