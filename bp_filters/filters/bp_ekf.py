"""Belief propagation with a Gaussian state and an extended Kalman update.

Single-sensor adaptation of Liping Bai's TrackerBP_EKF in BPTargetHandover.
https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP_centralized_EKF.py
"""

import numpy as np

from ..util.kinematics import Gate, Observations, symmetric
from .point import Alternatives, PointBP, State


class BPEKF(PointBP):
    """Moment-match the missed-detection and conditional EKF posteriors."""

    def predict(self, state: State, transition: np.ndarray, noise: np.ndarray) -> State:
        covariance = transition @ state.covariance @ transition.T + noise @ noise.T
        return State(transition @ state.mean, symmetric(covariance))

    def alternatives(self, state: State, scan: Observations, gate: Gate) -> Alternatives:
        h, s = gate.jacobian, gate.covariance
        normalizer = (2 * np.pi) ** (self.model.dimensions / 2) * np.sqrt(np.linalg.det(s))
        likelihood = np.exp(-0.5 * gate.distance_sq) / normalizer
        gain = np.linalg.solve(s, h @ state.covariance).T
        shifts = gate.innovation @ gain.T
        # Joseph form, shared by all detections at this linearization.
        residual = np.eye(len(state.mean)) - gain @ h
        updated = residual @ state.covariance @ residual.T + gain @ scan.noise @ gain.T

        def combine(miss: float, hits: np.ndarray) -> State:
            shift = hits @ shifts
            # Within-hypothesis covariance plus the spread of conditional means.
            covariance = miss * state.covariance + hits.sum() * updated
            covariance += (shifts.T * hits) @ shifts - np.outer(shift, shift)
            return State(state.mean + shift, symmetric(covariance))

        return Alternatives(likelihood, combine)

    def birth(self, scan: Observations, index: int) -> State:
        return State(scan.detections[index].initial_state(), scan.prior_covariance(index))
