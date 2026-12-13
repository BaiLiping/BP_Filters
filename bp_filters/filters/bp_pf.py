"""Particle BP with a bootstrap prediction and systematic resampling.

The upstream particle tracker is Florian Meyer's MTT-PIEEE-18.
https://github.com/meyer-ucsd/MTT-PIEEE-18

This single-sensor version builds on the Python adaptation in
BaiLiping/BPTargetHandover (TrackerBP.py).
"""

import numpy as np

from ..model import BPParameters, Model, Radar
from ..util.kinematics import Gate, Observations
from .point import Alternatives, PointBP, State


def moments(particles: np.ndarray) -> State:
    mean = particles.mean(axis=0)
    centered = particles - mean
    return State(mean, centered.T @ centered / len(particles), particles)


class BPPF(PointBP):
    """Track independent particle clouds and combine soft association hypotheses."""

    def __init__(
        self,
        model: Model | None = None,
        *,
        params: BPParameters | None = None,
        radar: Radar | None = None,
        num_particles: int = 1024,
        seed: int | None = None,
    ):
        super().__init__(model, params=params, radar=radar)
        if type(num_particles) is not int or num_particles < 2:
            raise ValueError("num_particles must be an integer of at least two")
        self.num_particles = num_particles
        self.rng = np.random.default_rng(seed)

    def predict(self, state: State, transition: np.ndarray, noise: np.ndarray) -> State:
        acceleration = self.rng.standard_normal((self.num_particles, self.model.dimensions))
        return moments(state.particles @ transition.T + acceleration @ noise.T)

    def alternatives(self, state: State, scan: Observations, gate: Gate) -> Alternatives:
        particles = state.particles
        d = self.model.dimensions
        error = scan.residual(scan.values[gate.indices, None], particles[:, :d]) / scan.std
        density = np.exp(-0.5 * np.sum(error**2, axis=-1)) / (
            (2 * np.pi) ** (d / 2) * np.prod(scan.std)
        )
        likelihood = density.mean(axis=1)
        totals = density.sum(axis=1, keepdims=True)
        conditional = np.divide(density, totals, out=np.zeros_like(density), where=totals > 0)

        def combine(miss: float, hits: np.ndarray) -> State:
            weights = miss / self.num_particles + np.einsum("i,ij->j", hits, conditional)
            weights /= weights.sum()
            # Report posterior moments before resampling to avoid Monte Carlo noise.
            mean = weights @ particles
            centered = particles - mean
            cov = (centered.T * weights) @ centered
            cdf = np.cumsum(weights)
            cdf[-1] = 1.0
            samples = (np.arange(self.num_particles) + self.rng.random()) / self.num_particles
            selected = np.searchsorted(cdf, samples, side="right")
            return State(mean, cov, particles[selected])

        return Alternatives(likelihood, combine)

    def birth(self, scan: Observations, index: int) -> State:
        d = self.model.dimensions
        initial = scan.detections[index].initial_state()
        shape = (self.num_particles, d)
        z = scan.values[index] + self.rng.normal(size=shape) * scan.std
        if scan.radar is not None:
            z = scan.radar.positions(z)
        velocity = self.rng.normal(initial[d:], self.model.velocity_std, shape)
        return moments(np.column_stack((z, velocity)))
