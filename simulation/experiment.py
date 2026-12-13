"""Paired Monte Carlo trials. Each compatible filter sees the same detections."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bp_filters.filters import FILTERS, canonical_name, make_filter
from bp_filters.filters.ett import DEFAULT_RADAR
from bp_filters.model import Estimate, ExtendedModel, Model, Radar
from bp_filters.util.gospa import GOSPA, calculate_gospa

from .extended import generate_extended
from .scenarios import Scan, generate_scenario

POINT_FILTERS = tuple(name for name in FILTERS if name != "ett")
POINT_RADAR = Radar(max_range=300 * np.sqrt(2))
POINT_RADAR_3D = Radar(position=(0, 0, 0), max_range=300 * np.sqrt(3))


@dataclass
class Trial:
    """Frame-aligned data, state estimates and metric values for one random seed."""

    seed: int
    scenario: str
    clutter_rate: float
    measurement_model: str
    features: bool
    num_particles: int
    frames: list[Scan]
    estimates: dict[str, list[np.ndarray]]
    reports: dict[str, list[list[Estimate]]]
    scores: dict[str, list[GOSPA]]
    bp_converged: dict[str, list[bool]]
    iterations: dict[str, list[int]]
    dimensions: int = 2


def filter_names(filters: Sequence[str], scenario: str) -> list[str]:
    """An extended object can produce several returns, a point object at most one."""
    compatible = ["ett"] if scenario == "extended" else list(POINT_FILTERS)
    if list(filters) == ["all"]:
        return compatible
    names = [canonical_name(f) for f in filters]
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose at least one filter, each only once")
    if not set(names) <= set(compatible):
        raise ValueError(
            "Use ett alone with --scenario extended and point filters with point scenarios"
        )
    return names


def simulation_filter(
    name: str,
    clutter_rate: float,
    *,
    radar: Radar | None = None,
    seed: int = 0,
    num_particles: int = 1024,
    dimensions: int = 2,
):
    """Use a positive clutter intensity even in simulations with no false returns."""
    name = canonical_name(name)
    if not 0 <= clutter_rate < np.inf:
        raise ValueError("clutter_rate must be nonnegative and finite")
    rate = max(clutter_rate, 1e-9)
    if name == "ett":
        if dimensions != 2:
            raise ValueError("The extended scenario uses a 2D radar")
        return make_filter(
            name, model=ExtendedModel(clutter_rate=rate), radar=radar or DEFAULT_RADAR
        )
    options = {} if name == "bp-ekf" else {"seed": seed, "num_particles": num_particles}
    model = Model(clutter_rate=rate, dimensions=dimensions)
    return make_filter(name, model=model, radar=radar, **options)


def run_trial(
    filters: Sequence[str],
    *,
    scenario: str | None = None,
    scans: int = 101,
    seed: int = 0,
    clutter_rate: float | None = None,
    num_particles: int = 1024,
    features: bool = False,
    measurement_model: str | None = None,
    dimensions: int = 2,
) -> Trial:
    """Run one sequence without giving the trackers ground truth or source labels."""
    if scenario is None:
        scenario = "extended" if list(filters) == ["ett"] else "crossing"
    names = filter_names(filters, scenario)
    extended = scenario == "extended"
    if measurement_model is None:
        measurement_model = "range-bearing" if extended else "cartesian"
    if measurement_model not in ("range-bearing", "cartesian"):
        raise ValueError("Expected measurement_model to be range-bearing or cartesian")
    if extended and (measurement_model != "range-bearing" or features):
        raise ValueError(
            "The extended scenario uses individual radar returns without detector features"
        )
    if clutter_rate is None:
        clutter_rate = 15.0 if extended else 10.0
    radar = None
    if extended:
        radar = DEFAULT_RADAR
    elif measurement_model == "range-bearing":
        radar = POINT_RADAR_3D if dimensions == 3 else POINT_RADAR
    trackers = {
        name: simulation_filter(
            name,
            clutter_rate,
            radar=radar,
            seed=seed,
            num_particles=num_particles,
            dimensions=dimensions,
        )
        for name in names
    }
    if extended:
        frames = generate_extended(
            scans, seed, trackers["ett"].model, clutter_rate=clutter_rate
        )
    else:
        frames = generate_scenario(
            scenario,
            scans,
            seed,
            clutter_rate=clutter_rate,
            features=features,
            radar=radar,
            dimensions=dimensions,
        )

    estimates = {name: [] for name in trackers}
    reports = {name: [] for name in trackers}
    scores = {name: [] for name in trackers}
    converged = {name: [] for name in trackers}
    iterations = {name: [] for name in trackers}
    for frame in frames:
        for name, tracker in trackers.items():
            output = tracker.step(frame.detections, dt=1.0)
            reports[name].append(output)
            states = np.array([e.mean for e in output]).reshape(
                -1, 5 if extended else 2 * dimensions
            )
            estimates[name].append(states)
            scores[name].append(calculate_gospa(frame.truth, states, dimensions=dimensions))
            converged[name].append(tracker.converged)
            iterations[name].append(tracker.iterations)
    return Trial(
        seed,
        scenario,
        clutter_rate,
        measurement_model,
        features,
        num_particles,
        frames,
        estimates,
        reports,
        scores,
        converged,
        iterations,
        dimensions,
    )


def mean_distances(trials: Sequence[Trial], name: str) -> np.ndarray:
    """Average GOSPA distances across trials for each scan."""
    return np.mean(
        [[score.distance for score in trial.scores[name]] for trial in trials], axis=0
    )


def write_metrics(path: Path, trials: Sequence[Trial]) -> None:
    """Store the unaveraged scores. Every row can be traced to its seed and scan."""
    path.parent.mkdir(parents=True, exist_ok=True)
    include_dimensions = any(trial.dimensions != 2 for trial in trials)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "scenario",
                "clutter_rate",
                "seed",
                "scan",
                "filter",
                "targets",
                "measurements",
                "estimates",
                "gospa",
                "localization_sq",
                "missed_sq",
                "false_sq",
                "bp_converged",
                "bp_iterations",
                "measurement_model",
                "features",
                "num_particles",
                *(["dimensions"] if include_dimensions else []),
            ]
        )
        for trial in trials:
            for name, scores in trial.scores.items():
                for i, score in enumerate(scores):
                    frame = trial.frames[i]
                    writer.writerow(
                        [
                            trial.scenario,
                            trial.clutter_rate,
                            trial.seed,
                            i,
                            name,
                            len(frame.truth),
                            len(frame.measurements),
                            len(trial.estimates[name][i]),
                            score.distance,
                            score.localization,
                            score.missed,
                            score.false,
                            trial.bp_converged[name][i],
                            trial.iterations[name][i],
                            trial.measurement_model,
                            trial.features,
                            trial.num_particles if name in ("bp-pf", "ne_bp") else None,
                            *([trial.dimensions] if include_dimensions else []),
                        ]
                    )
