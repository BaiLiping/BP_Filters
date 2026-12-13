"""Individual-return belief propagation for ETT.

The upstream association model comes from Florian Meyer's EOT-TSP-21.
https://github.com/meyer-ucsd/EOT-TSP-21

This adaptation of EOTFilterEKF.associate_bp in BaiLiping/EO_Target_Handover
passes raw measurement messages to the next iteration and the final update.

Each row represents one existing or candidate track. A candidate is tied to
its own return and may also explain returns with smaller column indices.
"""

from math import log, pi

import numpy as np
from scipy.special import expit, log_expit


def measurement_messages(claims: np.ndarray) -> np.ndarray:
    """Log share left for each track after clutter and all *other* claims."""
    n, m = claims.shape
    left = np.zeros((n + 1, m))
    right = np.full((n + 1, m), -np.inf)
    left[1:] = np.logaddexp.accumulate(np.vstack((left[:1], claims)), axis=0)[1:]
    right[:-1] = np.logaddexp.accumulate(claims[::-1], axis=0)[::-1]
    return -np.logaddexp(left[:-1], right[1:])


def log_density(error: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Batched bivariate normal log density. Covariances can broadcast over returns."""
    a, b, d = covariance[..., 0, 0], covariance[..., 0, 1], covariance[..., 1, 1]
    det = a * d - b**2
    x, y = error[..., 0], error[..., 1]
    return -log(2 * pi) - 0.5 * (np.log(det) + (d * x**2 - 2 * b * x * y + a * y**2) / det)


class ReturnGraph:
    """All candidates compete from pass one. Messages are stored in log space."""

    def __init__(
        self,
        z: np.ndarray,
        centers: np.ndarray,
        covariance: np.ndarray,
        spread: np.ndarray,
        log_odds: np.ndarray,
        log_c: np.ndarray,
        area: float,
    ):
        self.z, self.centers, self.covariance = z, centers, covariance
        self.spread, self.log_odds, self.log_c = spread, log_odds, log_c
        self.n, self.m = len(centers), len(z)
        self.old = self.n - self.m
        # The last M rows are proposals, in reverse order of their anchor.
        self.new = np.arange(self.old, self.n)
        self.own = np.arange(self.m - 1, -1, -1)
        self.other = np.ones((self.n, self.m), dtype=bool)
        self.other[self.new] = np.arange(self.m) < self.own[:, None]
        self.connected = self.other.copy()
        self.connected[self.new, self.own] = True
        self.anchor_odds = log_odds[self.new] + log_c[self.new] - log(area)
        self.initial_density = log_density(z - centers[:, None], (covariance + spread)[:, None])
        self.log_uniform = -log(area)

    def fold(self, alpha: np.ndarray, *, exclude: bool):
        """Apply the factors 1 + alpha c N(z; x, Y) sequentially in descending score.

        The first N rows use all non-anchor measurements. With exclude=True
        we also compute a separate Gaussian for each outgoing edge, omitting
        its recipient. An edge too weak to enter the update reuses the full row.
        """
        log_factor = alpha + self.log_c[:, None]
        scores = np.where(self.other, log_factor + self.initial_density, -np.inf)
        active = scores > -60
        order = np.argsort(-scores, axis=1, kind="stable")
        count = active.sum(axis=1)
        rows = np.arange(self.n)
        skip = np.full(self.n, -1)
        lookup = np.broadcast_to(rows[:, None], active.shape).copy()
        if exclude:
            extra, omitted = np.nonzero(active)
            lookup[extra, omitted] = self.n + np.arange(len(extra))
            rows = np.concatenate((rows, extra))
            skip = np.concatenate((skip, omitted))

        center, cov = self.centers[rows], self.covariance[rows]
        evidence = np.zeros(len(rows))
        for rank in range(count.max(initial=0)):
            selected = np.flatnonzero((count[rows] > rank) & (order[rows, rank] != skip))
            track = rows[selected]
            j = order[track, rank]
            error = self.z[j] - center[selected]
            prior = cov[selected]
            s = prior + self.spread[track]
            eta = log_factor[track, j] + log_density(error, s)
            evidence[selected] += np.logaddexp(0, eta)
            w = expit(eta)
            w[w <= 1e-12] = 0
            gain = prior @ np.linalg.inv(s)
            shift = (gain @ error[..., None])[..., 0]
            center[selected] += w[:, None] * shift
            spread = shift[:, :, None] * shift[:, None, :]
            cov[selected] += w[:, None, None] * ((1 - w)[:, None, None] * spread - gain @ prior)
            cov[selected, 1, 0] = cov[selected, 0, 1]
        return center, cov, evidence, lookup

    def track_messages(self, alpha: np.ndarray) -> np.ndarray:
        """A claim excludes the receiving measurement from its evidence and position."""
        center, cov, evidence, index = self.fold(alpha, exclude=True)
        odds = self.log_odds.copy()
        odds[self.new] = self.anchor_odds + alpha[self.new, self.own]
        density = log_density(self.z - center[index], cov[index] + self.spread[:, None])
        claims = log_expit(odds[:, None] + evidence[index]) + self.log_c[:, None] + density
        claims[~self.other] = -np.inf
        # An anchor is mandatory for this birth, so send odds instead of probability.
        claims[self.new, self.own] = self.anchor_odds + evidence[self.new]
        return claims

    def solve(self) -> tuple[np.ndarray, int, bool]:
        """Undamped BP. Each pass uses the complete output of the previous pass."""
        density = self.initial_density.copy()
        density[self.new] = self.log_uniform
        claims = log_expit(self.log_odds[:, None]) + self.log_c[:, None] + density
        claims[~self.other] = -np.inf
        claims[self.new, self.own] = self.anchor_odds
        alpha = measurement_messages(claims)
        for iteration in range(2, 101):
            updated = measurement_messages(self.track_messages(alpha))
            change = np.abs(np.exp(updated[self.connected]) - np.exp(alpha[self.connected]))
            alpha = updated
            if change.max(initial=0) < 1e-5:
                return alpha, iteration, True
        return alpha, 100, False
