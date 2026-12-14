"""Belief propagation with a Gaussian state and an extended Kalman update.

Single-sensor adaptation of Liping Bai's TrackerBP_EKF in BPTargetHandover.
https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP_centralized_EKF.py
"""

import numpy as np
from bayesian_filter.association import gaussian_likelihood
from bayesian_filter.filters import condition_gaussian, predict_moments

from ..util.kinematics import Gate, Observations, symmetric
from .point import Alternatives, PointBP, State


class BPEKF(PointBP):
    """Moment-match the missed-detection and conditional EKF posteriors."""

    def predict(self, state: State, transition: np.ndarray, noise: np.ndarray) -> State:
        mean, covariance = predict_moments(
            state.mean, state.covariance, transition, noise @ noise.T
        )
        return State(mean, symmetric(covariance))

    def alternatives(self, state: State, scan: Observations, gate: Gate) -> Alternatives:
        h, s = gate.jacobian, gate.covariance
        likelihood = gaussian_likelihood(gate.distance_sq, s)
        gain, updated = condition_gaussian(state.covariance, h, scan.noise, s)
        shifts = gate.innovation @ gain.T

        def combine(miss: float, hits: np.ndarray) -> State:
            # Symmetric hypotheses should cancel even with fused BLAS dot products.
            shift = np.sum(hits[:, None] * shifts, axis=0)
            # Within-hypothesis covariance plus the spread of conditional means.
            covariance = miss * state.covariance + hits.sum() * updated
            covariance += (shifts.T * hits) @ shifts - np.outer(shift, shift)
            return State(state.mean + shift, symmetric(covariance))

        return Alternatives(likelihood, combine)

    def birth(self, scan: Observations, index: int) -> State:
        return State(scan.detections[index].initial_state(), scan.prior_covariance(index))
