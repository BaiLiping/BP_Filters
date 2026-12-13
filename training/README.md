# Training the neural BP tracker

[Quick start](../README.md) · [Filter equations](../docs/filters.md#neural-enhanced-bp) ·
[Trainer](train_ne_bp.py) · [NumPy inference](../bp_filters/util/neural.py)

The package includes separate trained parameters for
[2D](../bp_filters/filters/weights.npz) and [3D](../bp_filters/filters/weights_3d.npz).
NE_BP selects the archive for the model dimensions automatically.
Only training and the optional inference parity test need PyTorch.

## What the network learns

This adaptation of [NEBPMOT](https://github.com/Peterbotliang/NEBPMOT)
uses the two BP solves and directed graph updates described by
[Liang and Meyer](https://arxiv.org/abs/2212.08340). It has a compact
appearance encoder for four simulated features. The original lidar feature
extractor, detector and trained checkpoint are outside the package.

- Each node combines a motion embedding with an appearance embedding.
  Motion inputs are the back-projected and current positions scaled by
  150 m, velocity scaled by 3 m/s, confidence and all entries of the
  state covariance divided by four. The planar network takes 23 inputs.
  The spatial network takes 46, including height, vertical velocity and
  the full 6 × 6 covariance. Missing appearance uses four zeros.
- Each active edge carries its row-normalized hit factor and both directed
  messages from the preliminary BP solve. The track-to-measurement ratio
  `φ` is bounded by the transform `φ / (1 + φ)`.
- Nodes and edges each have 32 channels. The network performs three rounds
  of directed edge updates, with a GRU node update between rounds.
- One head estimates the reliability of a detection from its score and
  appearance. A second head scores valid associations using both directions
  of each edge. At inference only positive edge corrections enter the
  second BP solve. A gated-out edge stays absent.

## Reproduce the weights

Run from the root of a source checkout. The default destination leaves the
bundled file intact.

```bash
python -m pip install -e ".[train,dev]"
python -m training.train_ne_bp --seed 314159 --graphs 4096 --epochs 16 \
  --output results/weights.npz
python -m training.train_ne_bp --dimensions 3 --seed 314159 --graphs 4096 --epochs 16 \
  --output results/weights_3d.npz
python -m pytest -q tests/test_ne_bp.py
```

Each example contains six predicted tracks and ten detections drawn around
two groups, with missed detections, new objects, clutter and isolated
chance matches. The generator samples whether a track exists before
sampling its detection. It varies prior uncertainty and confidence and
occasionally drops appearance or all optional features. Match and
detection labels enter only the training loss.

The trainer uses independent random streams for 4,096 training graphs and
256 validation graphs, one CPU thread, Adam with learning rate 0.002 and
a batch size of 64. Its loss adds binary cross-entropy over scored detections
and binary cross-entropy over admissible edges. It saves the epoch with
the lowest validation loss. Both packaged models used Python 3.12.3 on CPU.

| Dimensions | NumPy | SciPy | PyTorch | Best epoch | Validation loss |
| --- | --- | --- | --- | ---: | ---: |
| 2D | 2.2.6 | 1.15.3 | 2.6.0 | 15 | 0.352738 |
| 3D | 2.4.6 | 1.17.1 | 2.13.0+cu130 | 15 | 0.313409 |

Two independent 3D runs produced the same SHA-256 digest,
`a8777adec615d6eeb357937c2f3a766d1021812cb6fe43e77ac04aa8bed318db`.
Library versions can change the numerical results and archive bytes.
Training uses synthetic Cartesian graphs. Evaluate the model with the
intended sensor, particularly when using angular measurements.

Use the new weights explicitly to compare them with the packaged model.

```python
from bp_filters import Detection, make_filter

tracker = make_filter("ne_bp", seed=7, weights="results/weights.npz")
tracker.step([Detection(50, 5, score=0.93, appearance=(1.2, -1, 0.3, 1))])
tracker.step([Detection(51, 5, score=0.91, appearance=(1.1, -1, 0.2, 1))])
print(tracker.reliability, tracker.boost, tracker.association.hit)
```

The archive holds 32 named float32 parameter arrays. Inference checks all
names, shapes and finite values and loads with `allow_pickle=False`. The
[parity test](../tests/test_ne_bp.py) compares logits from the NumPy and
PyTorch implementations. For tracking results on a separate sequence,
see the [simulation comparison](../simulation/README.md#reproduce-the-point-comparison).
