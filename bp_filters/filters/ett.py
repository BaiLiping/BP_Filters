"""Single-sensor ETT with a coordinated-turn EKF and inverse-Wishart extents.

The upstream extended-object tracker is Florian Meyer's EOT-TSP-21.
https://github.com/meyer-ucsd/EOT-TSP-21

This version builds on Liping Bai's Python EOTFilterEKF in EO_Target_Handover
and passes association messages directly without averaging.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, log, pi, sin

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit, logit

from ..model import ExtendedEstimate, ExtendedModel, Observation, Radar, world_detections
from ..util.extended_association import ReturnGraph, log_density
from ..util.extent import expected_returns, matrix_root, turn, update_extent
from ..util.kinematics import radar_covariance, symmetric

DEFAULT_RADAR = Radar(range_std=0.5, bearing_std_deg=0.5)


@dataclass
class ExtendedTrack:
    track_id: int
    existence: float
    mean: np.ndarray
    covariance: np.ndarray
    extent: np.ndarray
    dof: float


class ETT:
    """Track extended targets from unordered individual returns at one sensor."""

    def __init__(self, model: ExtendedModel = ExtendedModel(), *, radar: Radar = DEFAULT_RADAR):
        if radar.dimensions != 2:
            raise ValueError("ETT requires a 2D radar")
        self.model = model
        self.radar = radar
        self.area = pi * radar.max_range**2
        self.tracks: list[ExtendedTrack] = []
        self.next_id = 1
        self.iterations = 0
        self.converged = True

    def step_polar(self, measurements: ArrayLike, dt: float = 1.0) -> list[ExtendedEstimate]:
        """Accept 2 × M scans of ranges (metres) and bearings (degrees)."""
        return self.step(self.radar.detections(measurements), dt)

    def step(
        self, detections: Sequence[Observation], dt: float = 1.0
    ) -> list[ExtendedEstimate]:
        """Predict, propose a birth per return, associate, update, prune and report."""
        if not 0 < dt < np.inf:
            raise ValueError("dt must be positive and finite")
        points = world_detections(detections, self.radar)
        z = np.array([(d.x, d.y) for d in points], dtype=float).reshape(-1, 2)
        candidates = [self.predict(t, dt) for t in self.tracks]
        candidates.extend(
            self.propose(point, self.next_id + j) for j, point in enumerate(z[::-1])
        )
        graph = self.build_graph(z, candidates)
        alpha, self.iterations, self.converged = graph.solve()
        self.update(graph, alpha, candidates)
        self.next_id += len(z)
        self.tracks = [t for t in candidates if t.existence >= 1e-3 and self.visible(t)]
        return self.extract_states()

    def predict(self, track: ExtendedTrack, dt: float) -> ExtendedTrack:
        mean, f = turn(track.mean, dt)
        noise = dt * f[:, 3:] * [self.model.acceleration_std, self.model.turn_acceleration_std]
        covariance = f @ track.covariance @ f.T + noise @ noise.T + 1e-9 * np.eye(5)
        angle = dt * track.mean[4]
        rotation = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
        extent = rotation @ track.extent @ rotation.T
        return ExtendedTrack(
            track.track_id,
            track.existence * self.model.survival_probability,
            mean,
            symmetric(covariance),
            symmetric(extent),
            track.dof,
        )

    def propose(self, point: np.ndarray, track_id: int) -> ExtendedTrack:
        """Condition the center on its anchor exactly once. Motion starts at zero."""
        extent = np.asarray(self.model.initial_extent)
        covariance = np.diag([0.0, 0.0, *self.model.birth_variance])
        covariance[:2, :2] = extent + radar_covariance(point, self.radar)
        return ExtendedTrack(
            track_id,
            0.0,
            np.r_[point, 0.0, 0.0, 0.0],
            covariance,
            extent,
            self.model.degrees_of_freedom,
        )

    def build_graph(self, z: np.ndarray, candidates: list[ExtendedTrack]) -> ReturnGraph:
        n = len(candidates)
        centers = np.empty((n, 2))
        covariance = np.empty((n, 2, 2))
        spread = np.empty_like(covariance)
        log_odds = np.empty(n)
        log_c = np.full(n, -np.inf)
        for i, t in enumerate(candidates):
            centers[i] = t.mean[:2]
            covariance[i] = t.covariance[:2, :2]
            rate = expected_returns(centers[i], t.extent, self.model, self.radar)
            spread[i] = t.extent + radar_covariance(centers[i], self.radar)
            prior = logit(t.existence) if i < len(self.tracks) else log(self.model.birth_rate)
            log_odds[i] = prior - rate  # The Poisson probability of zero returns.
            if rate > 0:
                log_c[i] = log(self.area / self.model.clutter_rate) + log(rate)
        return ReturnGraph(z, centers, covariance, spread, log_odds, log_c, self.area)

    def update(
        self, graph: ReturnGraph, alpha: np.ndarray, candidates: list[ExtendedTrack]
    ) -> None:
        centers, cov, evidence, _ = graph.fold(alpha, exclude=False)
        for i, t in enumerate(candidates):
            if i < graph.old:
                t.existence = float(expit(graph.log_odds[i] + evidence[i]))
                density = log_density(graph.z - centers[i], cov[i] + graph.spread[i])
                weights = expit(alpha[i] + graph.log_c[i] + density)
                t.mean, t.covariance, t.extent, t.dof = update_extent(
                    t.mean, t.covariance, t.extent, t.dof, graph.spread[i], graph.z, weights
                )
            else:
                j = i - graph.old
                log_odds = graph.anchor_odds[j] + alpha[i, graph.own[j]] + evidence[i]
                t.existence = float(expit(log_odds))
                t.mean[:2] = centers[i]
                t.covariance[:2, :2] = cov[i]

    def visible(self, track: ExtendedTrack) -> bool:
        """Near the boundary integrate the rate over four cubature points."""
        xy = track.mean[:2]
        if np.linalg.norm(xy - self.radar.position) <= self.radar.max_range:
            return True
        if self.model.min_expected_returns == 0:
            return False
        offsets = np.sqrt(2) * np.linalg.cholesky(track.covariance[:2, :2]).T
        rates = [
            expected_returns(xy + d, track.extent, self.model, self.radar)
            for d in np.vstack((offsets, -offsets))
        ]
        return np.mean(rates) >= self.model.min_expected_returns

    def extract_states(self) -> list[ExtendedEstimate]:
        return [
            ExtendedEstimate(
                t.track_id,
                t.mean.copy(),
                t.existence,
                t.covariance.copy(),
                matrix_root(t.extent),
                t.extent.copy(),
                t.dof,
            )
            for t in self.tracks
            if t.existence > 0.5
        ]

    def estimate_cardinality(self) -> float:
        return sum(t.existence for t in self.tracks)
