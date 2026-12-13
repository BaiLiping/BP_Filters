"""One point-target BP scan, independent of the continuous state representation.

The particle tracker originates in meyer-ucsd/MTT-PIEEE-18. The shared
recursion uses the Python versions of particle BP and EKF in
BaiLiping/BPTargetHandover. See bp_pf and bp_ekf for the source links.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import count

import numpy as np
from numpy.typing import ArrayLike

from ..model import BPParameters, Estimate, Model, Observation, Radar, world_detections
from ..util.association import Association, associate
from ..util.kinematics import Gate, Observations, motion


@dataclass
class State:
    mean: np.ndarray
    covariance: np.ndarray
    particles: np.ndarray | None = None


@dataclass
class Track:
    track_id: int
    existence: float
    state: State
    appearance: tuple[float, ...]


@dataclass
class Alternatives:
    """Likelihoods on gated edges and a state update conditional on existence."""

    likelihood: np.ndarray
    combine: Callable[[float, np.ndarray], State]


class PointBP(ABC):
    """Common Bernoulli recursion with a single prediction per scan."""

    def __init__(
        self,
        model: Model | None = None,
        *,
        params: BPParameters | None = None,
        radar: Radar | None = None,
    ):
        if model is None:
            model = Model(dimensions=radar.dimensions if radar is not None else 2)
        if radar is not None and radar.dimensions != model.dimensions:
            raise ValueError("Radar position must match model dimensions")
        self.model = model
        self.params = (
            BPParameters.for_dimensions(model.dimensions) if params is None else params
        )
        self.radar = radar
        self.tracks: list[Track] = []
        self.ids = count(1)
        self.initial = True
        self.association: Association | None = None
        self.converged = True
        self.iterations = 0

    def step(self, detections: Sequence[Observation], dt: float = 1.0) -> list[Estimate]:
        """Predict, form measurement hypotheses, pass messages and report surviving tracks."""
        d = self.model.dimensions
        scan = Observations(world_detections(detections, self.radar, d), self.model, self.radar)
        transition, noise = motion(dt, self.model.acceleration_std, d)
        self.tracks = [
            Track(
                t.track_id,
                t.existence * self.model.survival_probability,
                self.predict(t.state, transition, noise),
                t.appearance,
            )
            for t in self.tracks
        ]
        self.update(scan, dt)
        self.initial = False
        return self.extract_states()

    def step_polar(self, measurements: ArrayLike, dt: float = 1.0) -> list[Estimate]:
        """Accept range (m), azimuth (degrees) and optional elevation (degrees) rows."""
        if self.radar is None:
            raise ValueError("Pass radar=Radar(...) when constructing a polar tracker")
        return self.step(self.radar.detections(measurements), dt)

    @abstractmethod
    def predict(self, state: State, transition: np.ndarray, noise: np.ndarray) -> State:
        """Propagate a state by one scan."""

    @abstractmethod
    def alternatives(self, state: State, scan: Observations, gate: Gate) -> Alternatives:
        """Build the conditional state updates on the permitted edges."""

    @abstractmethod
    def birth(self, scan: Observations, index: int) -> State:
        """Initialize a track given that its detection comes from a new target."""

    def associate(
        self, miss: np.ndarray, hit: np.ndarray, odds: np.ndarray, scan: Observations, dt: float
    ) -> Association:
        return associate(miss, hit, odds, self.params)

    def update(self, scan: Observations, dt: float) -> None:
        n, m = len(self.tracks), len(scan.detections)
        pd = self.model.detection_probability
        clutter_density = self.model.clutter_rate / scan.volume
        rate = self.model.initial_birth_rate if self.initial else self.model.birth_rate
        odds = np.full(m, rate * pd / self.model.clutter_rate)
        miss = np.ones(n)
        # A miss outside the sensor's field of view leaves existence unchanged.
        existence_if_missed = np.array([t.existence for t in self.tracks])
        hit = np.zeros((n, m))
        choices = {}
        for i, t in enumerate(self.tracks):
            gate = scan.gate(t.state.mean, t.state.covariance)
            if gate is None:
                continue
            miss[i] = 1 - t.existence * pd
            existence_if_missed[i] = t.existence * (1 - pd) / miss[i]
            if gate.indices.size:
                choice = self.alternatives(t.state, scan, gate)
                hit[i, gate.indices] = t.existence * pd * choice.likelihood / clutter_density
                choices[i] = (gate.indices, choice)

        result = self.associate(miss, hit, odds, scan, dt)
        self.association = result
        self.iterations, self.converged = result.iterations, result.converged

        # A miss includes both absence and survival without detection. Only the
        # latter contributes to the state mixture conditional on existence.
        kept = []
        for i, t in enumerate(self.tracks):
            alive_miss = result.miss[i] * existence_if_missed[i]
            hits = result.hit[i]
            existence = min(1.0, alive_miss + hits.sum())
            if existence <= self.params.existence_threshold:
                continue
            t.existence = float(existence)
            if hits.any():
                indices, choice = choices[i]
                t.state = choice.combine(alive_miss / existence, hits[indices] / existence)
                j = int(np.argmax(hits))
                if hits[j] > 0.5 and scan.detections[j].appearance:
                    t.appearance = scan.detections[j].appearance
            kept.append(t)

        for j, existence in enumerate(result.birth):
            if existence > self.params.existence_threshold:
                kept.append(
                    Track(
                        next(self.ids),
                        float(existence),
                        self.birth(scan, j),
                        scan.detections[j].appearance,
                    )
                )
        self.tracks = kept

    def extract_states(self) -> list[Estimate]:
        """Return detached moments so callers can keep snapshots across scans."""
        return [
            Estimate(t.track_id, t.state.mean.copy(), t.existence, t.state.covariance.copy())
            for t in self.tracks
            if t.existence > self.params.extraction_threshold
        ]

    def estimate_cardinality(self) -> float:
        return sum(t.existence for t in self.tracks)
