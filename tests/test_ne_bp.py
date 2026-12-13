"""NE_BP must use learned evidence in both passes without requiring PyTorch at runtime."""

import numpy as np
import pytest

from bp_filters import BPParameters, Detection, make_filter
from bp_filters.util.neural import GraphNetwork


def test_birth_reliability_uses_learned_detector_scores_without_predecessors():
    t = make_filter("nebpmot", seed=7)
    t.step([Detection(20, 1, score=0.1), Detection(20, 1, score=0.9)])
    assert t.reliability[0] < 0.1 and t.reliability[1] > 0.9
    odds = (
        t.reliability
        * t.model.initial_birth_rate
        * t.model.detection_probability
        / t.model.clutter_rate
    )
    np.testing.assert_allclose(t.association.birth, odds / (1 + odds))
    assert t.boost.shape == (0, 2)


def test_same_position_different_appearance_breaks_association_symmetry():
    t = make_filter("ne_bp", seed=37)
    a = Detection(50, 5, score=0.94, appearance=(1.2, -1, 0.3, 1))
    b = Detection(50, 5, score=0.94, appearance=(-1, 1, -1, -1))
    t.step([a, b])
    t.step([b, a])
    np.testing.assert_allclose(t.preliminary.hit[:, 0], t.preliminary.hit[:, 1])
    assert np.all(t.boost[[0, 1], [1, 0]] > 0)
    assert np.all(t.association.hit[[0, 1], [1, 0]] > 0.9)
    assert np.all(t.association.hit.diagonal() < 0.01)
    assert t.iterations > t.preliminary.iterations


def test_gated_pair_cannot_be_restored_by_the_network():
    t = make_filter("ne_bp", seed=10)
    t.step([Detection(20, 0)])
    t.step([Detection(200, 200)])
    assert t.association.hit[0, 0] == t.boost[0, 0] == 0


def test_neural_weights_cannot_be_missing_or_malformed(tmp_path):
    path = tmp_path / "weights.npz"
    with pytest.raises(FileNotFoundError):
        make_filter("ne_bp", weights=path)
    np.savez(path, junk=np.ones(3))
    with pytest.raises(ValueError, match="parameters"):
        GraphNetwork(path)


def test_two_pass_iteration_cap_is_visible():
    t = make_filter("ne_bp", seed=5, params=BPParameters(max_iterations=1))
    t.step([Detection(10, 0)])
    t.step([Detection(10, 0)])
    assert t.iterations == 2 and not t.converged


@pytest.mark.parametrize("dimensions", [2, 3])
def test_numpy_inference_matches_torch_training_network(tmp_path, dimensions):
    torch = pytest.importorskip("torch")
    from training.train_ne_bp import Network, example

    torch.manual_seed(8)
    net = Network(dimensions).eval()
    net.save(tmp_path / "network.npz")
    numpy_net = GraphNetwork(tmp_path / "network.npz", dimensions)
    inputs = example(np.random.default_rng(42), dimensions)[:6]
    actual = numpy_net.forward(*inputs)
    tensors = [torch.as_tensor(a[None], dtype=torch.float32) for a in inputs]
    with torch.no_grad():
        expected = net(*tensors)
    for array, tensor in zip(actual, expected, strict=True):
        np.testing.assert_allclose(array, tensor[0].numpy(), atol=1e-5)
