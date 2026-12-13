"""Neural enhanced BP adapted from Mingchao Liang's NEBPMOT.

The two BP passes and directed graph updates follow the files below.
This implementation uses BP-PF particles and weights trained on synthetic graphs.
https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/sequential_bp.py
https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/gnn.py
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..model import BPParameters, Model, Radar
from ..util.association import Association, associate
from ..util.kinematics import Observations
from ..util.neural import GraphNetwork, edge_features, motion_features
from .bp_pf import BPPF


class NE_BP(BPPF):
    """Two BP passes with learned false alarm rejection and edge corrections."""

    def __init__(
        self,
        model: Model | None = None,
        *,
        params: BPParameters | None = None,
        radar: Radar | None = None,
        num_particles: int = 1024,
        seed: int | None = None,
        weights: str | Path | None = None,
    ):
        super().__init__(
            model, params=params, radar=radar, num_particles=num_particles, seed=seed
        )
        default = "weights_3d.npz" if self.model.dimensions == 3 else "weights.npz"
        path = Path(weights) if weights is not None else Path(__file__).with_name(default)
        self.network = GraphNetwork(path, self.model.dimensions)
        self.preliminary: Association | None = None
        self.reliability = np.empty(0)
        self.boost = np.empty((0, 0))

    def associate(
        self, miss: np.ndarray, hit: np.ndarray, odds: np.ndarray, scan: Observations, dt: float
    ) -> Association:
        self.preliminary = associate(miss, hit, odds, self.params)
        n, m = hit.shape
        size = 2 * self.model.dimensions
        means = np.empty((n + m, size))
        covariance = np.empty((n + m, size, size))
        confidence = np.empty(n + m)
        appearance = np.zeros((n + m, 4))
        for i, t in enumerate(self.tracks):
            means[i] = t.state.mean
            covariance[i] = t.state.covariance
            confidence[i] = t.existence
            if t.appearance:
                appearance[i] = t.appearance
        for j, d in enumerate(scan.detections):
            means[n + j] = d.initial_state()
            covariance[n + j] = scan.prior_covariance(j)
            confidence[n + j] = d.score
            if d.appearance:
                appearance[n + j] = d.appearance

        normalizer = miss + hit.sum(axis=1)
        quality, affinity = self.network.forward(
            motion_features(means, covariance, confidence, dt),
            appearance,
            edge_features(miss, hit, self.preliminary),
            miss / normalizer,
            1 + odds,
            hit > 0,
        )
        self.reliability = expit(quality.astype(float))
        self.boost = np.maximum(0, affinity.astype(float))

        # In normalized units, beta'_ij = omega_j beta_ij + ReLU(v_ij).
        # Undo the row scaling before BP so the original miss factor is unchanged.
        corrected = hit * self.reliability + normalizer[:, None] * self.boost
        final = associate(miss, corrected, odds * self.reliability, self.params)
        return replace(
            final,
            iterations=self.preliminary.iterations + final.iterations,
            converged=self.preliminary.converged and final.converged,
        )
