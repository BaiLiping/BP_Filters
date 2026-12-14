# BP Filters

Track point targets and extended objects with belief propagation (BP).
Four Python trackers share a scan-by-scan interface. Run them on generated
measurements or supply Cartesian positions or radar measurements.
BP-EKF, BP-PF and NE_BP support **2D and 3D** point tracking. ETT handles
extended objects in 2D.

[Implementations](bp_filters/filters/) · [Filter guide](docs/filters.md) ·
[Simulations](simulation/) · [Neural training](training/) ·
[Version 1.1](https://github.com/BaiLiping/BP_Filters/releases/tag/v1.1) ·
[Citation](CITATION.cff) · [MIT license](LICENSE)

## Filters and sources

Each mode links to its implementation here. The next column credits the
upstream source. [CITATION.cff](CITATION.cff) records the reference revisions.

| Mode | Upstream source | Returns per object per scan | Implementation here |
| --- | --- | --- | --- |
| [`bp-ekf`](bp_filters/filters/bp_ekf.py) | [BaiLiping/BPTargetHandover · EKF](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP_centralized_EKF.py) | 0 or 1 | Extended Kalman update with a mixture over assignments |
| [`bp-pf`](bp_filters/filters/bp_pf.py) | [meyer-ucsd/MTT-PIEEE-18](https://github.com/meyer-ucsd/MTT-PIEEE-18) | 0 or 1 | Weighted particles with systematic resampling |
| [`ne_bp`](bp_filters/filters/ne_bp.py) | [Peterbotliang/NEBPMOT · tracker](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/sequential_bp.py) and [graph network](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/gnn.py) | 0 or 1 | Particle BP, neural corrections and a second BP pass |
| [`ett`](bp_filters/filters/ett.py) | [meyer-ucsd/EOT-TSP-21](https://github.com/meyer-ucsd/EOT-TSP-21) | 0 or more | Undamped association, coordinated-turn EKF and inverse-Wishart extent |

All four modes run on a CPU with NumPy and SciPy. The neural tracker
selects [separate 2D and 3D weights](training/) trained on synthetic data.
Use one tracker per sensor and sequence.

ETT uses the [individual-return model of Meyer and Williams](https://arxiv.org/abs/2103.11279).
The MATLAB reference uses particles. This Python version uses analytical
state and extent updates and passes association messages without averaging.
See the [filter guide](docs/filters.md) for the adaptations and numerical checks.

## Get started

Use Python 3.10 or newer and Git. Installation fetches the pinned
[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0)
package for motion, radar geometry, Gaussian updates, resampling, point-target
association and GOSPA. The tracker interfaces and extended-object model live here.

```bash
git clone https://github.com/BaiLiping/BP_Filters.git
cd BP_Filters
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plot]"
```

For a minimal installation, use `python -m pip install -e .` and omit `--plot`.
The [package](bp_filters/) and [simulation runner](simulation/) follow the
layout of [RFS Filters](https://github.com/BaiLiping/RFS_Filters).

## Compare point trackers

```bash
bp-simulate --scenario crossing --filters all --features --seed 7 \
  --output results/crossing.csv --plot results/crossing.png
```

All three point trackers see the same shuffled detections. Four objects
meet at scan 50. Only NE_BP uses the optional detector scores and noisy
appearance descriptors. Omit `--features` for positions alone. The lower
panel shows GOSPA, a distance that penalizes position errors, missed targets
and false tracks. Lower is better.

![Four crossing targets and scan-by-scan GOSPA for BP-EKF, BP-PF and NE_BP](simulation/crossing.png)

## Track in 3D

Install from the current branch for 3D support. The v1.1 release covers 2D.
All six point scenarios support `--dimensions 3`. The Cartesian model
measures x, y and z. Choose `range-bearing` to measure slant range, azimuth
and elevation.

```bash
bp-simulate --scenario crossing --dimensions 3 --filters all \
  --measurement-model range-bearing --features --seed 7 \
  --output results/crossing-3d.csv --plot results/crossing-3d.png
```

In the middle row, the four targets meet at 150 m height on scan 50.
The lower panel scores all three coordinates.

![Plan views, height over time and 3D GOSPA for three point trackers](simulation/crossing-3d.png)

For Cartesian measurements, set `Model(dimensions=3)`. Pass `z` and `vz`
by keyword so existing positional velocity arguments keep their meaning.

```python
from bp_filters import Detection, Model, make_filter

tracker = make_filter("bp-ekf", model=Model(dimensions=3))
tracker.step([Detection(25, 12, z=15, vz=0.75)])
(track,) = tracker.step([Detection(25, 12, z=15.75)])
print(track.mean)  # [x, y, z, vx, vy, vz]
print(track.covariance.shape)  # (6, 6)
```

A three-coordinate radar position selects 3D automatically. Native
`RangeBearing` angles are **radians**. The matrix interface `step_polar`
uses **degrees** and takes one column per return.

```python
import numpy as np
from bp_filters import Radar, RangeBearing, make_filter

radar = Radar(position=(20, 5, 2), elevation_std_deg=0.5)
tracker = make_filter("ne_bp", radar=radar, seed=7)  # or "bp-pf"
tracker.step([RangeBearing(50, np.deg2rad(30), np.deg2rad(12))])
tracks = tracker.step_polar([[51], [30], [12]])
```

## Track extended objects

```bash
bp-simulate --scenario extended --filters ett --scans 31 --seed 7 \
  --output results/extended.csv --plot results/extended.png
```

ETT proposes a track for every return. A single object can explain
multiple returns. Each association pass replaces the previous messages
directly, without averaging. Dense groups of returns can make the messages
oscillate. The plot marks scans that reach the 100-pass limit, and the CSV
records `bp_converged` and `bp_iterations` for every scan.

![ETT tracks, extent ellipses and GOSPA. Orange crosses mark capped scans.](simulation/extended.png)

## Use the Python API

```python
from bp_filters import Detection, make_filter

tracker = make_filter("bp-ekf")
tracker.step([Detection(10, 5, vx=2)])
tracks = tracker.step([Detection(11, 5)], dt=0.5)
print(tracks[0].track_id, tracks[0].mean.tolist())  # 1 [11.0, 5.0, 2.0, 0.0]
```

Use a fresh tracker for each sequence. Pass elapsed seconds as `dt` and
an empty list for a scan with no returns. Each [estimate](bp_filters/model.py)
has a persistent ID, a state mean, covariance and existence probability
(`weight`). The default 2D point state is `[x, y, vx, vy]`. ETT reports
`[x, y, heading, speed, turn_rate]` and an extent matrix.

```python
import numpy as np
from bp_filters import Radar, RangeBearing, make_filter

tracker = make_filter("bp-pf", radar=Radar(position=(20, 5)), seed=7)
tracker.step([RangeBearing(50, np.pi / 6)])  # metres, radians
tracks = tracker.step_polar([[51], [30]])  # rows of metres and degrees
```

See the [simulation guide](simulation/README.md) for paired Monte Carlo
runs and [the filter guide](docs/filters.md) for the observation model,
association equations and implementation differences.

## Develop and test

```bash
python -m pip install -e ".[dev,plot]"
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```

The optional `train` extra enables the PyTorch parity test and
[retraining](training/README.md). To add a filter, register it in
[filters/__init__.py](bp_filters/filters/__init__.py) and test its measurement
model, empty scans and reporting behavior.

## Citation and credits

See [CITATION.cff](CITATION.cff) for software references and
[source acknowledgments](THIRD_PARTY_NOTICES.md) for the original
implementations, associated papers and license notices.
