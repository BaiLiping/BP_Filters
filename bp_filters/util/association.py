"""Sum-product association for point targets with uncertain existence.

The message updates follow performDataAssociationBP.m in meyer-ucsd/MTT-PIEEE-18.
Both backends share this solver, checked against compute_kappa_iota in
BaiLiping/BPTargetHandover's TrackerBP.py and TrackerBP_centralized_EKF.py.
"""

from dataclasses import dataclass

import numpy as np
from bayesian_filter.association import sum_product

from ..model import BPParameters


@dataclass(frozen=True)
class Association:
    """Track rows and measurement columns. Miss includes target nonexistence.

    The remaining mass of a column is split between a new track and clutter.
    The two message matrices are likelihood ratios, not probabilities.
    """

    miss: np.ndarray
    hit: np.ndarray
    birth: np.ndarray
    unused: np.ndarray
    to_measurement: np.ndarray
    to_track: np.ndarray
    iterations: int
    converged: bool


def associate(
    miss: np.ndarray,
    hit: np.ndarray,
    birth_odds: np.ndarray,
    params: BPParameters = BPParameters(),
) -> Association:
    """Run BP on one bipartite graph. A zero hit weight removes that edge.

    miss[i] = 1 - r_i p_D, hit[i,j] = r_i p_D L_ij / clutter_density,
    birth_odds[j] = detected birth intensity / clutter intensity.
    """
    birth_odds = np.asarray(birth_odds, dtype=float)
    if not np.all(birth_odds >= 0):
        raise ValueError("Birth odds must be nonnegative")
    # BP expresses edge weights in clutter units. An unused observation
    # can be clutter (weight 1) or a new track (weight birth_odds).
    xi = 1 + birth_odds
    result = sum_product(
        miss, hit, xi, max_iterations=params.max_iterations, tolerance=params.tolerance
    )
    return Association(
        miss=result.miss,
        hit=result.hit,
        birth=result.unused * (birth_odds / xi),
        unused=result.unused,
        to_measurement=result.to_measurement,
        to_track=result.to_track,
        iterations=result.iterations,
        converged=result.converged,
    )
