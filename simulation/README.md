# Simulation

[Get started](../README.md#get-started) · [Filter guide](../docs/filters.md) ·
[Trial runner](experiment.py) · [Scoring](../bp_filters/util/gospa.py)

Use `bp-simulate` after installing the package. Equivalent commands are
`python -m simulation` from the repository root and
`python -m bp_filters.simulation` after installation. Add `--help` for all options.

## Run a paired experiment

```bash
bp-simulate --scenario crossing --filters bp-ekf bp-pf ne_bp \
  --measurement-model range-bearing --features --particles 1024 \
  --scans 101 --trials 2 --seed 7 --clutter-rate 10 \
  --output results/radar.csv --plot results/radar.png
```

This runs seeds 7 and 8. Within each trial every filter receives the same
shuffled detections. Separate random streams produce motion, detections,
noise, clutter, permutations and optional features. Tracking has its own
random generator. Switching the order of the filters preserves the results.

The CSV contains 606 score rows (3 filters × 101 scans × 2 trials). The
position plots show the first trial. The lower panel averages the GOSPA
distances across trials at each scan. The terminal reports the arithmetic
mean across all scans and trials. Use the `plot` extra for figures.

Use `--clutter-rate 0` to suppress false returns. Because the association
factors divide by clutter density, the runner uses a small positive rate
of 10⁻⁹ in the filter for that case. This can strongly favor new tracks,
especially with several returns per object.

## Choose a scenario

Each scan advances time by one second. Scan numbers start at zero. The
first six scenarios use the same 2D and 3D motion and scheduling conventions
as [RFS Filters](https://github.com/BaiLiping/RFS_Filters/tree/d3385123b78e9f7b09f10db572a28b0ef04fa35b/simulation).
Choose `--dimensions 3` for spatial tracking. The default is 2D.
The encounter in the crossing scenarios occurs at `scans // 2`.

| Scenario | What happens |
| --- | --- |
| `separated` | Four targets start well apart. |
| `crossing` | Four targets meet at (150, 150) m or (150, 150, 150) m. |
| `varying` | Targets leave and enter, starting at scans 30 and 60. Try 301 scans. |
| `crossing-varying` | The number of targets changes on either side of the crossing. Try 241 scans. |
| `proximity` | Nearby targets travel in similar directions. |
| `multiple-changes` | Pairs of targets can enter and leave at the same time. Try 161 scans. |
| `extended` | Two turning objects produce scattered groups of individual radar returns. |

`--filters all` runs the three point trackers for a point scenario or ETT
for the extended scenario. Choosing `--filters ett` alone selects
`extended` automatically.

### Point detections

The [point generator](scenarios.py) applies independent random accelerations
with standard deviation 0.1 m/s² per axis. Each target has a detection
probability of 0.9 per scan. Clutter has a Poisson count with mean 10 by
default. The sensor determines the noise and clutter distribution.

| Measurement model | Standard deviations | Uniform clutter domain |
| --- | --- | --- |
| `cartesian` (default) | 1 m per axis | Square (2D) or cube (3D) of side 300 m |
| `range-bearing` in 2D | 1 m in range and 1° in azimuth | Range from 0 to 300√2 m and azimuth from −π to π, with the radar at the origin |
| `range-bearing` in 3D | 1 m in slant range and 1° per angle | Range from 0 to 300√3 m, azimuth from −π to π, elevation from −π/2 to π/2 |

For long runs, targets can leave the Cartesian clutter region. The radar
scores only targets with centers in range. Native radar measurements in
the trial use metres and radians. Plots convert them to Cartesian positions.
The [3D crossing example](crossing-3d.png) adds height against scan number
under each plan view. A spatial CSV includes a `dimensions` column. A
2D-only export keeps the original schema.

`--features` adds a score and four noisy appearance channels to each return.
Target scores follow Beta(5, 2), and false alarm scores follow Beta(2, 5).
Each target has a persistent standard normal signature. Each clutter return
gets an independent one. All descriptors receive additional Gaussian noise
with standard deviation 0.18. Only NE_BP uses the extra evidence. No tracker
receives ground truth, a source label or a true object ID.

### Extended returns

```bash
bp-simulate --scenario extended --filters ett --scans 31 --seed 7 \
  --output results/extended.csv --plot results/extended.png
```

The [extended generator](extended.py) simulates two elliptical objects and
a radar at the origin with a 120 m radius. The visible area and radar
resolution determine the Poisson return rate for each object. Individual
points scatter around its center and receive independent range and bearing
noise (0.5 m and 0.5° standard deviations). False returns are uniform in
the radar disk with a mean count of 15 per scan. ETT sees the individual
returns in shuffled order, with no clustering.

The [example](extended.png) has mean GOSPA **6.610 m**. On **24 of 31**
scans the undamped messages reached 100 passes without meeting the
convergence tolerance. These scans keep the last pass and remain in the
scores. Orange crosses mark them in the plot. The extent panel shows the
earliest frame with the most matched centers. The ellipses show the
spread of returns at two standard deviations.

## Read the score

GOSPA uses the target and estimated positions with cutoff 10 m, order 2
and α = 2. A missed target or extra track costs 50 m². An assigned pair
less than 10 m apart costs its squared separation. In 3D this includes
height. When scoring outside `run_trial`, use
`calculate_gospa(truth, estimates, dimensions=3)`. The CSV satisfies

```text
gospa² = localization_sq + missed_sq + false_sq
```

GOSPA here measures center positions and counts. It does not penalize ID
switches or errors in shape. Inspect `reports` to investigate those. The
CSV includes `bp_iterations` and `bp_converged` for each filter and scan.
NE_BP adds the iterations of both BP solves and requires both to converge.

```python
from bp_filters.simulation.experiment import run_trial

trial = run_trial(["ett"], scans=12, seed=7)
for scan, reports in enumerate(trial.reports["ett"]):
    for track in reports:
        print(scan, track.track_id, track.mean[:2], track.extent_covariance)
```

## Reproduce the point comparison

Each row below averages 2,020 scans per filter on the 2D crossing scenario
(seeds 100 through 119, 101 scans each, 1,024 particles per particle track).
All values are mean GOSPA in metres. The final column counts scans that
reached the BP limit in the order BP-EKF / BP-PF / NE_BP.

| Sensor | Extra features | BP-EKF | BP-PF | NE_BP | Capped scans |
| --- | --- | ---: | ---: | ---: | ---: |
| Cartesian | Off | 2.373 | 2.404 | 2.411 | 0 / 0 / 0 |
| Cartesian | On | 2.373 | 2.404 | 2.312 | 0 / 0 / 0 |
| Range and bearing | Off | 4.244 | 4.516 | 4.477 | 3 / 2 / 3 |
| Range and bearing | On | 4.244 | 4.516 | 4.450 | 3 / 2 / 3 |

```bash
for sensor in cartesian range-bearing; do
  bp-simulate --scenario crossing --filters all --measurement-model "$sensor" \
    --seed 100 --trials 20 --output "results/validation/$sensor-positions.csv"
  bp-simulate --scenario crossing --filters all --measurement-model "$sensor" \
    --seed 100 --trials 20 --features --output "results/validation/$sensor-features.csv"
done
```

These synthetic runs used Python 3.12.3, NumPy 2.5.5 and SciPy 1.18.1.
Different numerical libraries can affect resampling and subsequent tracks.
The results describe these sensor and feature distributions only.

### Repeat the comparison in 3D

The same 20 seeds, scan counts, features and particle budgets give these
mean **3D GOSPA** distances in metres. The assignment cost includes
vertical separation. The scenarios share the spatial initial states and
birth schedules of RFS Filters. For seed 7 the truth and shuffled
measurements agreed exactly across all six scenarios and both sensor
models over 101 scans each.

| Sensor | Extra features | BP-EKF | BP-PF | NE_BP | Capped scans |
| --- | --- | ---: | ---: | ---: | ---: |
| Cartesian | Off | 2.677 | 2.987 | 3.003 | 0 / 0 / 0 |
| Cartesian | On | 2.677 | 2.987 | 2.998 | 0 / 0 / 0 |
| Range, azimuth and elevation | Off | 6.114 | 7.974 | 7.986 | 0 / 0 / 0 |
| Range, azimuth and elevation | On | 6.114 | 7.974 | 7.840 | 0 / 0 / 0 |

BP-EKF had the lowest average error in these crossing trials. With radar
measurements the optional features reduced mean NE_BP error by 0.146 m.
All 24,240 filter updates converged with the default 3D settings.

```bash
for sensor in cartesian range-bearing; do
  bp-simulate --scenario crossing --dimensions 3 --filters all --measurement-model "$sensor" \
    --seed 100 --trials 20 --output "results/validation/3d-$sensor-positions.csv"
  bp-simulate --scenario crossing --dimensions 3 --filters all --measurement-model "$sensor" \
    --seed 100 --trials 20 --features --output "results/validation/3d-$sensor-features.csv"
done
```
