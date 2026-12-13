# BP Filters

Track point targets and extended objects with belief propagation (BP).
Four Python trackers share a scan-by-scan interface. Run them on generated
measurements or supply your own positions, ranges and bearings.

[Implementations](bp_filters/filters/) · [Filter guide](docs/filters.md) ·
[Simulations](simulation/) · [Neural training](training/) ·
[Citation](CITATION.cff) · [MIT license](LICENSE)

| Mode | Measurements per object per scan | State update |
| --- | --- | --- |
| [`bp-ekf`](bp_filters/filters/bp_ekf.py) | At most one | Extended Kalman filter with a mixture over assignments |
| [`bp-pf`](bp_filters/filters/bp_pf.py) | At most one | Weighted particles with systematic resampling |
| [`nebp`](bp_filters/filters/nebp.py) | At most one, optionally with score and appearance | Particle BP, graph neural network, second BP pass |
| [`ett-d`](bp_filters/filters/ett_d.py) | Several individual returns | Undamped BP, coordinated-turn EKF and inverse-Wishart extent |

All four modes run on a CPU with NumPy and SciPy. The neural tracker includes
[weights trained on synthetic data](training/). Each tracker handles one
planar sensor independently. This package has no handover or dataset interface.

## Get started

From the repository root, use Python 3.10 or newer.

```bash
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
meet at scan 50. Only NEBP uses the optional detector scores and noisy
appearance descriptors. Omit `--features` for positions alone. The lower
panel shows GOSPA, a distance that penalizes position errors, missed targets
and false tracks. Lower is better.

![Four crossing targets and scan-by-scan GOSPA for BP-EKF, BP-PF and NEBP](simulation/crossing.png)

## Track extended objects

```bash
bp-simulate --scenario extended --filters ett-d --scans 31 --seed 7 \
  --output results/extended.csv --plot results/extended.png
```

ETT-D proposes a track for every return. A single object can explain
multiple returns. Each association pass replaces the previous messages
directly, without averaging. Dense groups of returns can make the messages
oscillate. The plot marks scans that reach the 100-pass limit, and the CSV
records `bp_converged` and `bp_iterations` for every scan.

![ETT-D tracks, extent ellipses and GOSPA. Orange crosses mark capped scans.](simulation/extended.png)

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
(`weight`). Point trackers report `[x, y, vx, vy]`. ETT-D reports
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

## Acknowledgments

Classical BP follows [BPTargetHandover](https://github.com/BaiLiping/BPTargetHandover).
The neural mode adapts [Liang and Meyer's NEBPMOT](https://github.com/Peterbotliang/NEBPMOT).
ETT-D uses the individual-return formulation of
[Meyer and Williams](https://arxiv.org/abs/2103.11279).
See [third-party notices](THIRD_PARTY_NOTICES.md) and [CITATION.cff](CITATION.cff).
