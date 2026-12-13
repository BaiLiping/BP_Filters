"""Paired experiments, observation types, CSV output and headless rendering."""

import csv
import sys

import numpy as np
import pytest

from bp_filters import FILTERS, RangeBearing
from simulation.__main__ import main
from simulation.experiment import POINT_FILTERS, POINT_RADAR, run_trial
from simulation.scenarios import generate_scenario


def test_registry_and_compatible_scenarios():
    assert FILTERS == ("bp-ekf", "bp-pf", "ne_bp", "ett")
    with pytest.raises(ValueError, match="extended"):
        run_trial(["bp-pf", "ett"], scans=1)
    with pytest.raises(ValueError, match="extended"):
        run_trial(["ett"], scenario="extended", features=True)
    with pytest.raises(ValueError):
        run_trial(["ekf", "bp-ekf"])
    with pytest.raises(ValueError):
        run_trial([])


def test_paired_trials_independent_of_order_and_global_rng():
    settings = dict(scans=9, seed=3, features=True, num_particles=256)
    first = run_trial(["all"], **settings)
    second = run_trial(list(reversed(POINT_FILTERS)), **settings)
    assert first.scores == second.scores
    for name in POINT_FILTERS:
        for a, b in zip(first.estimates[name], second.estimates[name], strict=True):
            np.testing.assert_array_equal(a, b)
    for a, b in zip(first.frames, second.frames, strict=True):
        assert a.detections == b.detections


def test_appearance_changes_only_neural_inputs():
    simple = run_trial(["all"], seed=7, scans=10, num_particles=128)
    featured = run_trial(["all"], seed=7, scans=10, num_particles=128, features=True)
    for a, b in zip(simple.frames, featured.frames, strict=True):
        np.testing.assert_array_equal(a.measurements, b.measurements)
        np.testing.assert_array_equal(a.truth, b.truth)
        assert all(len(d.appearance) == 4 for d in b.detections)
        assert all(not d.appearance for d in a.detections)
    for name in ["bp-ekf", "bp-pf"]:
        assert simple.scores[name] == featured.scores[name]
    assert simple.scores["ne_bp"] != featured.scores["ne_bp"]


def test_radar_trial_preserves_native_coordinates():
    trial = run_trial(["all"], seed=8, scans=5, measurement_model="range-bearing")
    reference = generate_scenario("crossing", 5, seed=8, radar=POINT_RADAR)
    for a, b in zip(trial.frames, reference, strict=True):
        assert all(isinstance(d, RangeBearing) for d in a.detections)
        np.testing.assert_allclose([d.coordinates for d in a.detections], b.measurements)


def test_extended_trial_has_individual_returns_and_five_state_reports():
    trial = run_trial(["ett"], seed=7, scans=2)
    assert trial.scenario == "extended"
    assert tuple(trial.reports) == ("ett",)
    assert trial.frames[0].truth.shape == (2, 5)
    assert len(trial.frames[0].observations) > 2
    assert trial.frames[0].extents.shape == (2, 2, 2)
    assert all(x.shape[1] == 5 for x in trial.estimates["ett"])
    assert not all(trial.bp_converged["ett"])


def test_cli_csv_rows(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "scores.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bp-simulate",
            "--filters",
            "all",
            "--scans",
            "6",
            "--trials",
            "2",
            "--seed",
            "12",
            "--features",
            "--particles",
            "128",
            "--output",
            str(path),
        ],
    )
    main()
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * 6 * len(POINT_FILTERS)
    assert {row["filter"] for row in rows} == set(POINT_FILTERS)
    assert {row["seed"] for row in rows} == {"12", "13"}
    for row in rows:
        squared = sum(
            float(row[field]) for field in ("localization_sq", "missed_sq", "false_sq")
        )
        assert float(row["gospa"]) ** 2 == pytest.approx(squared)
        assert row["bp_converged"] in ("True", "False")
        assert int(row["bp_iterations"]) >= 0
        assert row["features"] == "True"


def test_extended_iteration_limit_reaches_stderr_and_csv(tmp_path, monkeypatch, capsys):
    path = tmp_path / "ett.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bp-simulate",
            "--scenario",
            "extended",
            "--scans",
            "1",
            "--seed",
            "7",
            "--output",
            str(path),
        ],
    )
    main()
    assert "iteration limit" in capsys.readouterr().err
    with path.open() as file:
        (row,) = csv.DictReader(file)
    assert row["bp_converged"] == "False" and row["bp_iterations"] == "100"


@pytest.mark.parametrize("names", [["bp-pf", "ne_bp"], ["ett"]])
def test_optional_headless_plot(tmp_path, names):
    pytest.importorskip("matplotlib")
    from simulation.plot import plot_results

    trial = run_trial(names, scans=2, seed=7)
    path = tmp_path / "trial.png"
    plot_results(path, [trial], trial.scenario)
    assert path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "args",
    [
        ["--trials", "0"],
        ["--particles", "1"],
        ["--output", "."],
        ["--filters", "bogus"],
        ["--scans", "0"],
        ["--clutter-rate", "-1"],
        ["--filters", "ett", "--scenario", "crossing"],
    ],
)
def test_invalid_cli_options(args, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bp-simulate", *args])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_csv_and_plot_cannot_collide(tmp_path, monkeypatch):
    output = tmp_path / "plot.png"
    output.write_text("existing")
    monkeypatch.setattr(
        sys, "argv", ["bp-simulate", "--plot", str(tmp_path / "plot"), "--output", str(output)]
    )
    with pytest.raises(SystemExit):
        main()
    assert output.read_text() == "existing"


@pytest.mark.parametrize("measurement_model", ["cartesian", "range-bearing"])
def test_spatial_trials_have_paired_measurements_and_reproducible_outputs(measurement_model):
    settings = dict(
        scenario="separated",
        scans=5,
        seed=2,
        dimensions=3,
        measurement_model=measurement_model,
        num_particles=128,
    )
    a = run_trial(["all"], features=True, **settings)
    b = run_trial(list(reversed(POINT_FILTERS)), features=True, **settings)
    plain = run_trial(["bp-ekf"], **settings)
    assert a.scores == b.scores
    assert plain.scores["bp-ekf"] == a.scores["bp-ekf"]
    for first, second in zip(a.frames, plain.frames, strict=True):
        np.testing.assert_array_equal(first.measurements, second.measurements)
        if measurement_model == "range-bearing":
            np.testing.assert_allclose(
                [d.coordinates for d in first.detections], first.measurements
            )
            assert np.all(np.abs(first.measurements[:, 2]) < np.pi / 2)
    for name in POINT_FILTERS:
        assert all(states.shape[1] == 6 for states in a.estimates[name])
        for x, y in zip(a.estimates[name], b.estimates[name], strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("sensor", ["range-bearing", "cartesian"])
def test_spatial_cli_metrics_and_figure(tmp_path, monkeypatch, sensor):
    pytest.importorskip("matplotlib")
    csv_path, plot_path = tmp_path / "scores.csv", tmp_path / "crossing.png"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bp-simulate",
            "--dimensions",
            "3",
            "--scenario",
            "separated",
            "--measurement-model",
            sensor,
            "--scans",
            "3",
            "--features",
            "--particles",
            "128",
            "--output",
            str(csv_path),
            "--plot",
            str(plot_path),
        ],
    )
    main()
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * len(POINT_FILTERS)
    assert all(r["dimensions"] == "3" and r["measurement_model"] == sensor for r in rows)
    assert plot_path.read_bytes().startswith(b"\x89PNG")


def test_spatial_scenarios_require_compatible_models():
    with pytest.raises(ValueError, match="2D radar"):
        run_trial(["ett"], dimensions=3)
    with pytest.raises(ValueError, match="dimensions"):
        generate_scenario("crossing", dimensions=3, radar=POINT_RADAR)
    with pytest.raises(ValueError, match="dimensions"):
        generate_scenario("crossing", dimensions=1)
