"""Check the BP factors against explicit enumeration on trees and on limiting cases."""

from itertools import product

import numpy as np
import pytest

from bp_filters import BPParameters
from bp_filters.util.association import associate


def exact(miss, hit, odds):
    """Enumerate assignments. Each unclaimed measurement contributes 1 + birth odds."""
    n, m = hit.shape
    marginal = np.zeros((n, m + 1))
    birth = np.zeros(m)
    total = 0.0
    for assignment in product(range(m + 1), repeat=n):
        claimed = [v for v in assignment if v]
        if len(set(claimed)) != len(claimed):
            continue
        free = [j for j in range(m) if j + 1 not in assignment]
        weight = np.prod(
            [miss[i] if v == 0 else hit[i, v - 1] for i, v in enumerate(assignment)]
        )
        weight *= np.prod(1 + odds[free])
        marginal[np.arange(n), assignment] += weight
        birth[free] += weight * odds[free] / (1 + odds[free])
        total += weight
    return marginal / total, birth / total


@pytest.mark.parametrize(
    "edges", [[[4, 3, 0], [0, 7, 2]], [[9], [3], [8]], [[1, 0, 4]], [[0, 0]]]
)
def test_exact_on_trees(edges):
    hits = np.asarray(edges)
    n, m = hits.shape
    miss = np.linspace(0.1, 0.7, n)
    odds = np.linspace(0.5, 2.0, m)
    expected, births = exact(miss, hits, odds)
    result = associate(miss, hits, odds)
    assert result.converged
    np.testing.assert_allclose(result.miss, expected[:, 0])
    np.testing.assert_allclose(result.hit, expected[:, 1:])
    np.testing.assert_allclose(result.birth, births)
    assert np.all(result.to_track[hits == 0] == 0)


@pytest.mark.parametrize(("n", "m"), [(0, 0), (3, 0), (0, 4)])
def test_empty_graph(n, m):
    result = associate(np.ones(n), np.zeros((n, m)), np.ones(m))
    assert result.iterations == 0 and result.converged
    assert result.hit.shape == (n, m)
    np.testing.assert_array_equal(result.miss, np.ones(n))
    np.testing.assert_array_equal(result.birth, np.full(m, 0.5))


def test_dominant_edge_does_not_cancel_other_evidence():
    result = associate([0.1], [[1e25, 2]], [0, 1])
    assert result.to_measurement[0, 0] == pytest.approx(1e25 / 1.1)
    np.testing.assert_allclose(result.to_track, [[1.0, 0.5]])


@pytest.mark.parametrize("iterations", [1, 1000])
def test_loopy_competition_and_convergence_reporting(iterations):
    result = associate(
        [0.4, 0.3], [[2, 1], [1, 5]], [0.2, 0.3], BPParameters(max_iterations=iterations)
    )
    assert result.converged == (iterations > 1)
    np.testing.assert_allclose(result.hit.sum(axis=1) + result.miss, 1)
    np.testing.assert_allclose(result.hit.sum(axis=0) + result.unused, 1)
    assert np.all((0 <= result.birth) & (result.birth <= result.unused))


@pytest.mark.parametrize(
    "bad", [([0], [[1]], [1]), ([1], [[-1]], [1]), ([1], [[1]], [np.inf]), ([1], [1], [0])]
)
def test_invalid_factors(bad):
    with pytest.raises(ValueError):
        associate(*bad)
