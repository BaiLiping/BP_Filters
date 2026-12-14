# Filter guide

[Quick start](../README.md) · [Models](../bp_filters/model.py) ·
[Simulations](../simulation/) · [NE_BP training](../training/)

Choose a filter by considering how many returns an object can produce.
A point target produces zero or one detection. An extended object can
produce several. Applying point-target association to individual returns
from an extended object can create several tracks on the same object.

## Classical point-target BP

Start at [`PointBP.step`](../bp_filters/filters/point.py). Both backends
use the same [motion and observation models](../bp_filters/util/kinematics.py)
and [association adapter](../bp_filters/util/association.py). They use
[Bayesian Filter](https://github.com/BaiLiping/Bayesian_Filter/tree/v0.1.0/bayesian_filter)
for the constant-velocity transition, sensor geometry, Gaussian conditioning,
systematic resampling, sum-product messages and GOSPA. BP_Filters sets the
clutter and birth odds, updates existence and selects the state representation.

1. Predict a constant-velocity state `[x, y, vx, vy]` or
   `[x, y, z, vx, vy, vz]` and multiply existence by the survival
   probability. One acceleration draw per axis drives
   position by `dt² / 2` and velocity by `dt`.
2. Compute the likelihood of each detection for each predicted track.
   Discard edges beyond the squared Mahalanobis gate. For a predicted
   center outside radar coverage, the scan gives no detection evidence.
3. Exchange messages on the track–detection graph. Each measurement can
   belong to one old track, a new track or clutter.
4. Update existence, condition the state mixture on existence and create
   a tentative track from each sufficiently likely birth. Prune weak
   tracks, then report those above the extraction threshold.

### The association factors

Let `rᵢ` be predicted existence, `pD` the detection probability and `Lᵢⱼ`
the predicted measurement density. With clutter density `λc` and detected
birth density `λb`, the unnormalized factors are

```text
missᵢ  = (1 − rᵢ) + rᵢ (1 − pD)
hitᵢⱼ  = rᵢ pD Lᵢⱼ / λc
oddsⱼ  = λb / λc
ξⱼ     = 1 + oddsⱼ
```

The implementation uses a uniform birth and clutter density in the same
measurement domain. Their ratio is `pD × birth_rate / clutter_rate`.
The first scan uses `initial_birth_rate`. Rates are per scan. After a
miss, a surviving, previously detected track remains a Bernoulli hypothesis.
There is no persistent intensity for targets that have never been detected.

Each message excludes the edge it is sent on.

```text
φᵢⱼ = hitᵢⱼ / (missᵢ + Σₖ≠ⱼ hitᵢₖ νᵢₖ)
νᵢⱼ = 1 / (ξⱼ + Σₗ≠ᵢ φₗⱼ)
```

The solver uses forward and backward sums to avoid cancellation. It stops
when the maximum relative change of the active `ν` messages is at most
`1e-8`. The default limit per solve is 1,000 passes in 2D and 10,000
in 3D. A dense crossing at low clutter density can take several thousand
passes. Passing `params=BPParameters(...)` overrides these defaults.
A cap sets `converged=False` if convergence has yet to occur.
If a column is overallocated, the solver scales it to sum to one and gives
the removed mass back to misses.

Normalize each row of `[missᵢ, hitᵢ₁ νᵢ₁, …]` to get the track marginals.
For a miss, the conditional existence is `rᵢ (1 − pD) / missᵢ`. For a hit,
it is one. A new track exists with probability
`P(no existing track used j) × oddsⱼ / (1 + oddsⱼ)`. You can inspect these
quantities in `tracker.association` after a step. Rows refer to tracks entering
the scan, columns to detections in input order.

### State representations

| Mode | Likelihood | Posterior given existence |
| --- | --- | --- |
| [BP-EKF](../bp_filters/filters/bp_ekf.py) | Gaussian innovation density with an analytic radar Jacobian | Joseph covariance update for each hit, followed by moment matching including between-hypothesis spread |
| [BP-PF](../bp_filters/filters/bp_pf.py) | Average of the nonlinear measurement likelihood over predicted particles | Combine the miss and normalized conditional particle weights, calculate moments, then resample systematically |

For Cartesian positions BP-EKF reduces to a linear Kalman update. For a
radar the likelihood is evaluated in native sensor coordinates, with
wrapped azimuth innovations. BP-PF also uses a local Gaussian gate to decide
which pairs require particle likelihoods. Set `Model(gate=float("inf"))`
to evaluate every pair in the field of view.

### Three-dimensional observations

Set `Model(dimensions=3)` for Cartesian measurements. Each hit needs a
measured `z`. Optional `vz` initializes births and defaults to zero. A
three-coordinate `Radar.position` selects 3D when no model is supplied.
Explicit model and radar dimensions must agree.

For radar-relative position `(x, y, z)`, let `ρ = hypot(x, y)` and
`r = hypot(ρ, z)`. The measurement is `[r, atan2(y, x), atan2(z, ρ)]`.
Azimuth increases from +x toward +y. Elevation lies strictly between
−π/2 and π/2. Azimuth is undefined on the vertical radar axis. The
tracker rejects such returns and coasts a prediction on the axis.
BP-EKF projects the position covariance with the analytic Jacobian.
Particle filters evaluate the slant range and both angles for every
particle on gated edges. At birth, the EKF propagates sensor covariance
through the inverse projection and the particle filters sample in the
sensor coordinates before converting to the world frame.

Cartesian clutter intensity is the mean count divided by `area` (m²) or
`volume` (m³). For radar the denominator is `2π × max_range` in 2D and
`2π² × max_range` in 3D, for uniform range and angle coordinates. The
Gaussian likelihood includes the corresponding two or three normalization
factors. The default squared gate is 25 in both cases.

### Inputs and differences from the point-target source

BP-EKF follows [`TrackerBP_centralized_EKF.py`](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP_centralized_EKF.py)
in BaiLiping/BPTargetHandover.

BP-PF originates in Florian Meyer's [meyer-ucsd/MTT-PIEEE-18](https://github.com/meyer-ucsd/MTT-PIEEE-18).
See [`trackerBP.m`](https://github.com/meyer-ucsd/MTT-PIEEE-18/blob/d2e02df90d85aca5ad1120d80f8ba66946e903ca/trackerBP.m)
for the particle recursion and [`performDataAssociationBP.m`](https://github.com/meyer-ucsd/MTT-PIEEE-18/blob/d2e02df90d85aca5ad1120d80f8ba66946e903ca/performDataAssociationBP.m)
for message passing. [Meyer et al.](https://doi.org/10.1109/JPROC.2018.2789427)
describe the underlying method. The single-sensor implementation here builds
on the intermediate Python adaptation [`TrackerBP.py`](https://github.com/BaiLiping/BPTargetHandover/blob/d78dbc7835b4c59a64b4db4fa0ccf1dfc22fd4fd/TrackerBP.py)
in BaiLiping/BPTargetHandover.

- `Detection(x, y, vx, vy)` uses world coordinates in metres and m/s.
  Velocities initialize new tracks. A radar tracker accepts converted
  positions or native `RangeBearing(range_m, bearing, elevation)` values
  with angles in radians. Omit elevation in 2D.
  Bearings increase counterclockwise from the positive x axis.
- `step_polar(z)` accepts rows of range in metres, azimuth in **degrees**
  and, in 3D, elevation in **degrees**. Use `np.empty((3, 0))` for a 3D
  scan with zero columns, or call `step([])`. Both `bearing_std_deg`
  and `elevation_std_deg` are standard deviations in degrees.
- Both point backends use the configured acceleration scale and include
  nonexistence in the miss factor. Birth evidence uses one analytical
  ratio in both. The birth probability accounts for an unused detection
  once. IDs increase monotonically as tracks are created.
- Defaults are for the provided simulations. Use one tracker per sensor
  and sequence. A call to `step` advances the clock.

## Neural enhanced BP

[NE_BP](../bp_filters/filters/ne_bp.py) adapts
[Peterbotliang/NEBPMOT](https://github.com/Peterbotliang/NEBPMOT)
and follows [Liang and Meyer](https://arxiv.org/abs/2212.08340), equations 31–40.
The graph updates come from [`utils/gnn.py`](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/gnn.py)
and the two-pass association from [`utils/sequential_bp.py`](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/sequential_bp.py).
The compact feature encoder and [simulation-trained weights](../training/)
are specific to BP Filters.

NE_BP inherits particle prediction, conditional likelihoods and resampling
from BP-PF. The following operations replace the association stage.

1. Solve the ordinary graph. Build motion features from position, velocity,
   covariance and confidence. Pair them with the appearance embeddings.
2. Run three rounds of a shared directed-edge network with recurrent node
   updates. As in the source implementation, the detector head uses the new
   appearance embedding and score. The edge head uses both directed messages.
3. For each detection estimate a reliability `ωⱼ` in (0, 1). For each
   admissible edge produce a nonnegative correction `μᵢⱼ`. For row sum
   `Cᵢ = missᵢ + Σⱼ hitᵢⱼ`, form the new factors

   ```text
   hit′ᵢⱼ = ωⱼ hitᵢⱼ + Cᵢ μᵢⱼ
   odds′ⱼ = ωⱼ oddsⱼ
   miss′ᵢ = missᵢ
   ```

4. Solve the graph again. Use the corrected marginals for the particle
   and existence updates. With no existing tracks, the detector head still
   affects birth probabilities. With no compatible edge, the graph cannot
   turn a gated-out return into a hit.

Inspect `preliminary`, `reliability`, `boost` and `association` after a scan.
The iteration count adds both passes. Both must converge for the combined
flag to be true. The [training guide](../training/) covers the changes
to the input features and network width for simulation.

## Extended target tracking

[ETT](../bp_filters/filters/ett.py) originates in Florian Meyer's
[meyer-ucsd/EOT-TSP-21](https://github.com/meyer-ucsd/EOT-TSP-21).
The MATLAB tracker uses particles for kinematics and extent. Its
[`dataAssociationBP.m`](https://github.com/meyer-ucsd/EOT-TSP-21/blob/c20402f637e9ac7775c3b6973076d7aab58b66f4/_common/dataAssociationBP.m)
computes the measurement messages for the individual-return model of
[Meyer and Williams](https://arxiv.org/abs/2103.11279).

The intermediate Python adaptation, `EOTFilterEKF` in
[BaiLiping/EO_Target_Handover](https://github.com/BaiLiping/EO_Target_Handover/blob/06436511b8ba2e53df1ed80cfbd1ff7cc667d36d/Filters/EOT/distributed_EOT/EOT_Filter_EKF.py)
(private), uses analytical EKF and inverse-Wishart updates and averages
successive measurement messages. BP Filters keeps the analytical updates.
Its [`ReturnGraph.solve`](../bp_filters/util/extended_association.py) uses
each new message directly, including the last pass.

1. Predict `[x, y, heading, speed, turn_rate]` under coordinated turns.
   Angles are in radians. Rotate the extent by `turn_rate × dt`.
2. Determine the Poisson rate of returns from the visible elliptical
   footprint and radar resolution. Subtract this rate from the predicted
   log-odds of existence to account for zero returns.
3. Propose one birth per measurement in reverse input order. Its anchor
   initializes the center with covariance `initial_extent + R`. Heading,
   speed and turn rate start at zero. Each proposal can also explain
   lower-indexed returns. Existing tracks connect to every return.
4. Run [undamped association](../bp_filters/util/extended_association.py).
   All candidates compete from pass one. Each return sends every candidate
   the reciprocal of one plus the other candidates' claims. To send a
   claim back, a track updates its position and existence using the other
   connected returns. The implementation batches these leave-one-out
   updates and works in log space.
5. Update old track kinematics from the weighted centroid, and the extent
   from the scatter and centroid innovation. Newborns use the additional
   returns to refine their centers. Prune below 0.001 and check visibility
   near the field-of-view boundary. Report above 0.5. There is no merge step.

Every pass directly replaces the measurement messages. Starting on pass
two, a maximum absolute change below `1e-5` ends iteration. If the messages
oscillate, pass 100 supplies the output and `tracker.converged` is false.
For example, the [regression test](../tests/test_ett.py) checks that the
next pass receives the exact messages just computed, including in a two-cycle.

An [extended estimate](../bp_filters/model.py) includes the extent covariance
`E`, its symmetric square root `A` as `extent`, and the inverse-Wishart
degrees of freedom. The position block of the 5 × 5 state covariance
describes uncertainty about the center. The 2 × 2 extent covariance describes
the spread of returns around it.

For example, the following scan has four returns from one object. The
coordinates have already been converted to metres in the radar's world
frame. The tracker estimates one center.

```python
import numpy as np
from bp_filters import Detection, make_filter

rng = np.random.default_rng(433)
points = rng.normal([80, 4], [1.4, 1.3], size=(4, 2))
tracker = make_filter("ett")
tracks = tracker.step([Detection(x, y) for x, y in points])
print(tracker.converged, tracker.iterations)  # True 6
print(tracks[0].mean[:2].round(2))  # [80.09  4.24]
```

## Checks against the reference implementations

The [tests](../tests/) run without the reference repositories. The following
comparisons were also run during development to check the adaptations.

| Component | Comparison | Result |
| --- | --- | --- |
| Point BP | Matched association factors on 50 random graphs for each of the two Python trackers in BPTargetHandover | Maximum absolute difference below 5 × 10⁻⁹ in messages and assignment marginals. Motion and birth changes are described above. |
| NE_BP | 64 synthetic graphs with the same weights, embedded inputs and edge mask in NumPy and the [upstream graph network](https://github.com/Peterbotliang/NEBPMOT/blob/0a54dc85dceae5387015d4c10fe2dd81f0cc97ea/utils/gnn.py) | Maximum absolute differences below 3 × 10⁻⁷ in detection probability and 7 × 10⁻⁶ in edge logits. This checks the graph operations only. |
| ETT | The single-sensor EOT EKF recursion with pass averaging removed, on the [31-scan example](../simulation/README.md#extended-returns) and 36 additional scans with clusters, clutter, boundary returns and empty scans | Identical retained and reported IDs, pass counts and convergence flags on all 67 scans. Maximum absolute difference below 8 × 10⁻¹¹ over state means, covariances, existence, extent and degrees of freedom. |

Agreement with the undamped reference includes its oscillations. In the
[three-scan regression](../tests/test_ett.py), six nearby returns cause a
two-cycle that leaves no track at pass 100. The following scans acquire a
track and update its extent. To inspect these cases, check `converged` after
each step and keep the original measurement order when replaying a scan.
