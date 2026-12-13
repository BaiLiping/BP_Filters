"""Headless simulation figures. Matplotlib is only required for --plot."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bp_filters.filters.ett import DEFAULT_RADAR
from bp_filters.util.extent import matrix_root

from .experiment import POINT_RADAR, POINT_RADAR_3D, Trial, mean_distances
from .scenarios import to_xy

_COLORS = {"bp-ekf": "#00689D", "bp-pf": "#C4481B", "ne_bp": "#008264", "ett": "#00689D"}
_TRUTH = "#172F47"
_CAPPED = "#C4481B"


def _limits(points, margin):
    """Square window around the displayed scene, preserving one metre per axis unit."""
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    radius = np.max(high - low) / 2 + margin
    return dict(
        xlim=center[0] + np.array([-radius, radius]),
        ylim=center[1] + np.array([-radius, radius]),
    )


def _paths(axis, first: Trial, name: str):
    truth = np.vstack([frame.truth[:, :2] for frame in first.frames])
    measurements = np.vstack([frame.measurements for frame in first.frames])
    extended = name == "ett"
    if first.measurement_model == "range-bearing":
        radar = POINT_RADAR_3D if first.dimensions == 3 else POINT_RADAR
        measurements = to_xy(measurements, DEFAULT_RADAR if extended else radar)
    # Zoom in on the objects. Radar clutter may be outside the displayed window.
    bounds = truth if extended and len(truth) else np.vstack((truth, [0, 0], [300, 300]))
    estimates = np.vstack(first.estimates[name])
    color = _COLORS[name]
    axis.scatter(*measurements[:, :2].T, s=6, c="#C7D2DB", lw=0, label="Returns")
    axis.scatter(*truth.T, s=14, c=_TRUTH, lw=0, label="Truth")
    axis.scatter(
        *estimates[:, :2].T,
        s=22 if extended else 12,
        marker="+",
        color=color,
        lw=1.2,
        label="Estimates",
    )
    axis.set(
        **_limits(bounds, 12 if extended else 5), aspect="equal", xlabel="x (m)", ylabel="y (m)"
    )
    axis.set_title(f"{name.upper()}  ·  seed {first.seed}", color=color, weight="bold", size=12)
    axis.legend(
        loc="lower center",
        ncols=3,
        fontsize=8,
        framealpha=0.93,
        handletextpad=0.15,
        columnspacing=0.8,
        markerscale=1.5,
    )


def _heights(axis, trial: Trial, name: str):
    """Keep distinct heights visible even where two targets overlap in xy."""
    for states, color, marker in (
        ([frame.truth for frame in trial.frames], _TRUTH, "o"),
        (trial.estimates[name], _COLORS[name], "+"),
    ):
        scans = np.repeat(np.arange(len(states)), [len(s) for s in states])
        axis.scatter(scans, np.vstack(states)[:, 2], color=color, marker=marker, s=12, lw=1)
    axis.set(xlabel="Scan", ylabel="z (m)")
    if len(trial.frames) == 1:
        axis.set_xticks([0])


def _extents(axis, trial):
    # Pick the earliest frame with the most matched centers. The score panel
    # below always includes every scan, including those without a report.
    scores = trial.scores["ett"]
    index = max(range(len(scores)), key=lambda i: len(scores[i].assignment))
    frame = trial.frames[index]
    z = to_xy(frame.measurements, DEFAULT_RADAR)
    axis.scatter(*z.T, s=14, color="#A1B3C5", lw=0, label="Returns")
    theta = np.linspace(0, 2 * np.pi, 128)
    circle = np.array([np.cos(theta), np.sin(theta)])

    def ellipse(center, root, color, label, style):
        xy = center[:, None] + 2 * root @ circle
        axis.plot(*xy, color=color, label=label, lw=1.6, ls=style)
        axis.scatter(*center, color=color, s=16, marker="+" if style == "--" else "o")

    for i, state in enumerate(frame.truth):
        ellipse(
            state[:2], matrix_root(frame.extents[i]), _TRUTH, "Truth" if i == 0 else None, "-"
        )
    for i, report in enumerate(trial.reports["ett"][index]):
        ellipse(
            report.mean[:2],
            report.extent,
            _COLORS["ett"],
            "Estimates" if i == 0 else None,
            "--",
        )
    centers = np.vstack((frame.truth[:, :2], trial.estimates["ett"][index][:, :2]))
    axis.set(
        **_limits(centers if len(centers) else np.zeros((1, 2)), 9),
        aspect="equal",
        xlabel="x (m)",
        ylabel="y (m)",
    )
    axis.set_title(f"2σ extent ellipses  ·  scan {index}", color=_TRUTH, weight="bold", size=12)
    axis.legend(
        loc="lower center",
        ncols=3,
        fontsize=8,
        framealpha=0.93,
        handletextpad=0.15,
        columnspacing=0.8,
    )


def plot_results(path: Path, trials: Sequence[Trial], scenario: str) -> None:
    """Show the first trial in space and average GOSPA over all trials at each scan."""
    try:
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
    except ImportError as exc:
        raise ImportError("Install plotting support with pip install '.[plot]'") from exc

    first = trials[0]
    names = list(first.estimates)
    extended = scenario == "extended"
    spatial = first.dimensions == 3
    columns = 2 if extended else len(names)
    figure = Figure(
        figsize=(max(7, 4.65 * columns), 10.4 if spatial else 7.7), layout="constrained"
    )
    heights = [1.6, 0.9, 1] if spatial else [1.6, 1]
    grid = figure.add_gridspec(len(heights), columns, height_ratios=heights)
    title = "Extended targets" if extended else scenario.replace("-", " ").capitalize()
    sensor = "Range and bearing" if first.measurement_model == "range-bearing" else "Cartesian"
    if spatial:
        title += " in 3D"
        if first.measurement_model == "range-bearing":
            sensor = "Range, azimuth and elevation"
    features = "  ·  Scores and appearance" if first.features else ""
    scans = len(first.frames)
    figure.suptitle(
        f"{title}  ·  {sensor}{features}  ·  {scans} scans",
        weight="bold",
        color="#182A3A",
        size=14,
    )
    errors = figure.add_subplot(grid[-1, :])
    for i, name in enumerate(names):
        _paths(figure.add_subplot(grid[0, i]), first, name)
        if spatial:
            axis = figure.add_subplot(grid[1, i])
            _heights(axis, first, name)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        values = mean_distances(trials, name)
        errors.plot(
            values,
            label=f"{name.upper()}   {values.mean():.3f} m",
            color=_COLORS[name],
            lw=1.7,
            marker="o" if len(values) == 1 else None,
        )
        capped = np.flatnonzero(
            [not all(t.bp_converged[name][j] for t in trials) for j in range(scans)]
        )
        if len(capped):
            errors.scatter(
                capped,
                values[capped],
                color=_CAPPED,
                zorder=4,
                marker="x",
                s=32,
                label=f"{name.upper()} reached limit"
                + (" in ≥1 trial" if len(trials) > 1 else ""),
            )
    if extended:
        _extents(figure.add_subplot(grid[0, 1]), first)

    count = len(trials)
    errors.set_title(
        f"Mean GOSPA per scan over {count} trials" if count > 1 else "GOSPA per scan",
        loc="left",
        size=11,
        weight="bold",
        color="#182A3A",
    )
    errors.set(xlabel="Scan", ylabel="GOSPA (m)", ylim=(0, None))
    if scans == 1:
        errors.set_xticks([0])
    else:
        errors.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 5, 10]))
    errors.margins(x=0.015)
    errors.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.26), ncols=3, frameon=False, fontsize=9
    )
    for axis in figure.axes:
        axis.set_axisbelow(True)
        axis.grid(color="#E2E9F0", lw=0.65)
        axis.tick_params(labelsize=9, colors="#42586E")
        axis.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color("#BDCAD6")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=155)
