"""Train the detection and association heads on independent synthetic graphs.

The network adapts utils/gnn.py from Peterbotliang/NEBPMOT to simulated
appearance features. This trainer produces BP Filters' own weights.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bp_filters import BPParameters
from bp_filters.util.association import associate
from bp_filters.util.neural import WIDTH, edge_features, motion_features, motion_width


class MLP(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.fc1 = nn.Linear(inputs, hidden)
        self.fc2 = nn.Linear(hidden, outputs)
        self.ln = nn.LayerNorm(hidden) if outputs == 1 else None

    def forward(self, x):
        x = F.leaky_relu(self.fc1(x))
        if self.ln is not None:
            return self.fc2(self.ln(x)).squeeze(-1)
        return F.leaky_relu(self.fc2(x))


class Network(nn.Module):
    """The simulation version of NEBPMOT's bipartite graph neural network."""

    def __init__(self, dimensions: int = 2):
        super().__init__()
        h = WIDTH
        self.confidence_index = 3 * dimensions
        self.init_motion = MLP(motion_width(dimensions), h // 2, h // 2)
        self.init_app = MLP(4, h // 2, h // 2)
        self.edge_mlp = MLP(2 * h + 2, h, h)
        self.node_mlp = MLP(h + 1, h, h)
        self.node_gru = nn.GRUCell(h, h)
        self.new_mlp = MLP(h // 2 + 1, h // 2, 1)
        self.edge_v = MLP(h + 1, h, 1)

    def forward(self, motion, appearance, edges, miss, xi, mask):
        batch, n, m = mask.shape
        app = self.init_app(appearance)
        node = torch.cat((self.init_motion(motion), app), dim=-1)
        quality = self.new_mlp(
            torch.cat((app[:, n:], motion[:, n:, self.confidence_index, None]), dim=-1)
        )
        factors = torch.cat((miss, xi), dim=1).unsqueeze(-1)
        for iteration in range(3):
            a = node[:, :n, None].expand(-1, -1, m, -1)
            b = node[:, None, n:].expand(-1, n, -1, -1)
            forward = self.edge_mlp(torch.cat((a, a - b, edges[..., :2]), dim=-1))
            backward = self.edge_mlp(torch.cat((b, b - a, edges[..., [0, 2]]), dim=-1))
            if iteration < 2:
                to_tracks = (backward * mask[..., None]).sum(dim=2)
                to_detections = (forward * mask[..., None]).sum(dim=1)
                incoming = torch.cat((to_tracks, to_detections), dim=1)
                x = self.node_mlp(torch.cat((incoming, factors), dim=-1))
                node = self.node_gru(x.flatten(0, 1), node.flatten(0, 1)).reshape(
                    batch, n + m, WIDTH
                )
        affinity = self.edge_v(torch.cat((forward + backward, edges[..., :1]), dim=-1))
        return quality, affinity * mask

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, **{name: p.detach().cpu().numpy() for name, p in self.state_dict().items()}
        )


def example(rng, dimensions: int = 2):
    """Two nearby groups, uncertain predicted tracks, misses, births and clutter."""
    n, m, d = 6, 10, dimensions
    centers = rng.uniform(-60, 260, (2, d))
    position = np.repeat(centers, 3, axis=0) + rng.normal(0, rng.uniform(0.5, 6), (n, d))
    velocity = rng.normal(0, 1.5, (n, d))
    variance = rng.uniform(0.2, 5, n)
    cov = np.tile(np.eye(2 * d), (n + m, 1, 1))
    cov[:n, :d, :d] *= variance[:, None, None]
    cov[:n, d:, d:] *= rng.uniform(0.1, 2.4, (n, 1, 1))
    cov[n:, d:, d:] *= 1.5**2
    existence = rng.choice([0.00045, 0.0045, 0.083, 0.5, 0.95, 0.999], n)
    # Sample track existence before detection. Include isolated chance
    # encounters of a tentative track and an unrelated observation.
    visible = rng.random(n) < 0.9 * existence
    isolated = rng.random(n) < 0.35
    position[isolated] = rng.uniform(-60, 260, (isolated.sum(), d))
    z = centers[rng.integers(0, 2, m)] + rng.normal(0, 4, (m, d))
    nearby = np.flatnonzero(isolated & ~visible)
    z[nearby] = position[nearby] + rng.normal(0, 3, (len(nearby), d))
    indices = np.flatnonzero(visible)
    z[indices] = position[indices] + rng.normal(size=(len(indices), d)) * np.sqrt(
        1 + variance[indices, None]
    )
    real = np.r_[visible, rng.random(m - n) < 0.25]
    scores = np.where(real, rng.beta(5, 2, m), rng.beta(2, 5, m))
    app = rng.normal(size=(n + m, 4))
    app[n + indices] = app[indices] + rng.normal(0, 0.25, (len(indices), 4))
    if rng.random() < 0.25:
        app[:] = 0
    if rng.random() < 0.35:
        scores[:] = 1.0  # Neutral input when the detector only supplies positions.
        app[:] = 0

    # No truth fields enter the model. Project a Gaussian
    # predictive density through the same gate and BP used for inference.
    distance_sq = np.sum((position[:, None] - z) ** 2, axis=2) / (variance[:, None] + 1)
    likelihood = np.exp(-0.5 * distance_sq) / (2 * np.pi * (1 + variance[:, None])) ** (d / 2)
    miss = 1 - 0.9 * existence
    hit = (0.9 * (300**d / 10) * existence[:, None]) * likelihood * (distance_sq <= 25)
    odds = np.full(m, 0.0045)
    bp = associate(miss, hit, odds, BPParameters.for_dimensions(d))
    edges = edge_features(miss, hit, bp)
    means = np.vstack(
        (np.column_stack((position, velocity)), np.column_stack((z, np.zeros_like(z))))
    )
    motion = motion_features(means, cov, np.r_[existence, scores], 1.0)
    labels = np.zeros_like(hit)
    labels[indices, indices] = 1
    return motion, app, edges, miss / (miss + hit.sum(axis=1)), 1 + odds, hit > 0, real, labels


def dataset(count, rng, dimensions: int = 2):
    examples = [example(rng, dimensions) for _ in range(count)]
    return [torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*examples, strict=True)]


def loss(network, batch):
    quality, affinity = network(*batch[:6])
    mask, real, matches = batch[5:]
    # The neutral score carries no detector information, so train the
    # rejection head only on examples with an actual confidence signal.
    valid = batch[0][:, mask.shape[1] :, network.confidence_index] < 1
    quality_loss = F.binary_cross_entropy_with_logits(quality, real, reduction="none")
    detection = (quality_loss * valid).sum() / valid.sum().clamp_min(1)
    edge = F.binary_cross_entropy_with_logits(affinity, matches, reduction="none")
    association = (edge * mask).sum() / mask.sum().clamp_min(1)
    return detection + association


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, choices=(2, 3), default=2)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--graphs", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--output", type=Path, help="Defaults to results/weights[_3d].npz")
    args = parser.parse_args()
    if args.output is None:
        filename = "weights_3d.npz" if args.dimensions == 3 else "weights.npz"
        args.output = Path("results") / filename
    if args.graphs < 1 or args.epochs < 1 or args.seed < 0 or args.output.suffix != ".npz":
        parser.error("Use positive counts, a nonnegative seed and an .npz output")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train_rng, validation_rng = np.random.SeedSequence(args.seed).spawn(2)
    training = dataset(args.graphs, np.random.default_rng(train_rng), args.dimensions)
    validation = dataset(256, np.random.default_rng(validation_rng), args.dimensions)
    network = Network(args.dimensions)
    optimizer = torch.optim.Adam(network.parameters(), lr=2e-3)
    best = float("inf")
    for epoch in range(args.epochs):
        network.train()
        for indices in torch.randperm(args.graphs).split(64):
            value = loss(network, [x[indices] for x in training])
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            validation_loss = loss(network, validation).item()
        if validation_loss < best:
            best = validation_loss
            network.save(args.output)
        print(
            f"Epoch {epoch + 1:2d}   validation loss {validation_loss:.6f}   best {best:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
