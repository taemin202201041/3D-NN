"""Neuron coordinates and the distance matrix used by the spatial penalty — STATIC version.

Coordinates are fixed for the whole run (neighbour spacing = 1).
The dynamic-coordinate team's copy of this file (동적_모델/layout.py) keeps the same interface
and adds trainable coordinates; every other file is identical between the two folders.

Interface used by model.py / run.py:
    geom.distance()            tf.Tensor [N, N] used in the penalty (normalised as configured)
    geom.extra_loss()          extra loss on coordinates (0 for static)
    geom.variables             trainable coordinate variables ([] for static)
    geom.apply_gradients(g)    update coordinates (no-op for static)
    geom.on_epoch_end(epoch)   hook (no-op for static)
    geom.distance_numpy()      numpy copy of distance() for structure metrics
    geom.io_nodes(n)           (input_nodes, output_nodes) on opposite faces, for model.io="restricted"
    geom.summary()             dict written to the result JSON
"""

from __future__ import annotations

import numpy as np


def make_coords(kind: str, shape: list[int], spacing: float, seed: int, n_clusters: int = 4) -> np.ndarray:
    dim = len(shape)
    n = int(np.prod(shape))
    hi = (np.asarray(shape) - 1) * spacing
    if kind == "grid":
        g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, dim)
        return g.astype(np.float64) * spacing
    rng = np.random.default_rng(seed)
    if kind == "random":
        return rng.uniform(0, hi, size=(n, dim))
    if kind == "cluster":
        centers = rng.uniform(0, hi, size=(n_clusters, dim))
        pts = centers[np.arange(n) % n_clusters] + rng.normal(0, 0.5 * spacing, size=(n, dim))
        return np.clip(pts, 0, hi)
    raise ValueError(f"unknown layout.kind {kind}")


def pairwise(c: np.ndarray) -> np.ndarray:
    return np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))


def normalise(d: np.ndarray, how: str) -> np.ndarray:
    if how == "none":
        return d
    if how == "mean1":
        off = ~np.eye(len(d), dtype=bool)
        return d / d[off].mean()
    raise ValueError(f"unknown layout.distance_norm {how}")


class Geometry:
    mode = "static"

    def __init__(self, cfg: dict):
        import tensorflow as tf

        lay = cfg["layout"]
        self.dim = int(lay["dim"])
        self.shape = list(lay["shape"][str(self.dim)])
        if int(np.prod(self.shape)) != cfg["model"]["units"]:
            raise ValueError(f"layout {self.shape} has {np.prod(self.shape)} nodes, model.units={cfg['model']['units']}")
        self.kind, self.spacing, self.norm = lay["kind"], float(lay["spacing"]), lay["distance_norm"]
        self.coords0 = make_coords(self.kind, self.shape, self.spacing, lay.get("seed", 0))
        self.raw = pairwise(self.coords0)
        self.d_np = normalise(self.raw, self.norm).astype(np.float32)
        self.D = tf.constant(self.d_np)
        self.variables = []

    def attach(self, model):
        return None

    def distance(self):
        return self.D

    def extra_loss(self):
        return 0.0

    def apply_gradients(self, grads):
        return None

    def on_epoch_end(self, epoch: int):
        return None

    def distance_numpy(self) -> np.ndarray:
        return self.d_np

    def io_nodes(self, n: int = 25):
        axis = self.dim - 1 if self.dim == 3 else 0
        order = np.argsort(self.coords0[:, axis], kind="stable")
        return np.sort(order[:n]), np.sort(order[-n:])

    def summary(self) -> dict:
        off = ~np.eye(len(self.raw), dtype=bool)
        return {"mode": self.mode, "kind": self.kind, "dim": self.dim, "shape": self.shape,
                "spacing": self.spacing, "distance_norm": self.norm, "n_nodes": len(self.raw),
                "mean_dist_raw": round(float(self.raw[off].mean()), 4),
                "max_dist_raw": round(float(self.raw.max()), 4),
                "max_dist_used": round(float(self.d_np.max()), 4)}
