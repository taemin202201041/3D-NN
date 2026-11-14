"""Neuron coordinates and the distance matrix used by the spatial penalty — DYNAMIC version.

Same interface as 정적_모델/layout.py; every other file is identical between the two folders.
Coordinates start on the same grid (neighbour spacing 1) and move during training.

layout.dynamic.method
    position  coordinates are trainable: gradient of the penalty pulls connected neurons together.
              Rules:
                1) stay inside the box [0, (shape-1)*spacing] (clipped after each update)
                   + repulsion  λ Σ_{i≠j} relu(min_dist - d_ij)^2  so neurons do not collapse
                2) own learning rate (coord_lr), separate Adam
                3) frozen for the first epochs, opened from `open_epoch` (1-based)
    swap      BIMT-style: after each epoch (from open_epoch) swap the positions of neuron pairs when
              that lowers Σ |W|·D; positions stay on the grid, so the distance distribution is unchanged.
    both      position + swap.
    relayout  train `open_epoch` epochs on the grid, then rearrange ONCE (greedy swaps until no swap lowers
              Σ|W|·D: related neurons end up close), then continue training with positions fixed.

Interface used by model.py / run.py: see 정적_모델/layout.py. Extra methods here:
    attach(model), set_coords(c), coords_numpy()
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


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


class Geometry:
    mode = "dynamic"

    def __init__(self, cfg: dict):
        lay = cfg["layout"]
        dyn = lay["dynamic"]
        self.dim = int(lay["dim"])
        self.shape = list(lay["shape"][str(self.dim)])
        n = int(np.prod(self.shape))
        if n != cfg["model"]["units"]:
            raise ValueError(f"layout {self.shape} has {n} nodes, model.units={cfg['model']['units']}")
        self.kind, self.spacing, self.norm = lay["kind"], float(lay["spacing"]), lay["distance_norm"]
        self.method = dyn["method"]
        self.open_epoch = int(dyn["open_epoch"])
        self.lr, self.rep, self.min_dist = float(dyn["coord_lr"]), float(dyn["repulsion"]), float(dyn["min_dist"])
        self.swaps_per_epoch = int(dyn.get("swaps_per_epoch", 10))
        self.coords0 = make_coords(self.kind, self.shape, self.spacing, lay.get("seed", 0)).astype(np.float32)
        self.hi = ((np.asarray(self.shape) - 1) * self.spacing).astype(np.float32)
        self.coords = tf.Variable(self.coords0, trainable=False, name="coords")
        self.is_open = tf.Variable(0.0, trainable=False)
        self.offdiag = tf.constant(1.0 - np.eye(n, dtype=np.float32))
        self.variables = [self.coords] if self.method in ("position", "both") else []
        self.relayout_passes = 0
        # Adam state for the coordinates (kept separate from the weight optimizer, rule 2)
        self._m = tf.Variable(tf.zeros_like(self.coords0), trainable=False)
        self._v = tf.Variable(tf.zeros_like(self.coords0), trainable=False)
        self._t = tf.Variable(0.0, trainable=False)
        self.model = None
        self.n_swaps = 0
        self.rng = np.random.default_rng(int(cfg["seed"]))

    # -------------------------------------------------------------- core
    def attach(self, model):
        self.model = model

    def _raw(self):
        c = tf.convert_to_tensor(self.coords)
        diff = c[:, None, :] - c[None, :, :]
        return tf.sqrt(tf.reduce_sum(diff * diff, -1) + 1e-12) * self.offdiag

    def distance(self):
        d = self._raw()
        if self.norm == "mean1":
            d = d / (tf.reduce_sum(d) / tf.reduce_sum(self.offdiag))
        return d

    def extra_loss(self):
        if self.method not in ("position", "both") or self.rep == 0:
            return 0.0
        d = self._raw()
        return self.rep * tf.reduce_sum(tf.square(tf.nn.relu(self.min_dist - d)) * self.offdiag)

    def apply_gradients(self, grads):
        g = grads[0]
        if g is None:
            return
        g = g * self.is_open
        self._t.assign_add(self.is_open)
        b1, b2 = 0.9, 0.999
        self._m.assign(b1 * self._m + (1 - b1) * g)
        self._v.assign(b2 * self._v + (1 - b2) * g * g)
        t = tf.maximum(self._t, 1.0)
        step = self.lr * (self._m / (1 - b1 ** t)) / (tf.sqrt(self._v / (1 - b2 ** t)) + 1e-7)
        self.coords.assign(tf.clip_by_value(self.coords - step * self.is_open, 0.0, self.hi))

    def on_epoch_end(self, epoch: int):
        if self.method == "relayout":
            if epoch + 1 == self.open_epoch and self.model is not None:
                self._relayout()
            return
        if epoch + 1 >= self.open_epoch:
            self.is_open.assign(1.0)
            if self.method in ("swap", "both") and self.model is not None:
                self._swap()

    def _relayout(self, max_passes: int = 30):
        """Train a little, then rearrange ONCE: greedy swaps over every neuron until no swap lowers
        Σ|W|·D (or max_passes), then keep the new positions fixed for the rest of training."""
        for _ in range(max_passes):
            before = self.n_swaps
            self.swaps_per_epoch, keep = len(self.coords0), self.swaps_per_epoch
            self._swap()
            self.swaps_per_epoch = keep
            if self.n_swaps == before:
                break
        self.relayout_passes = _ + 1

    def _swap(self):
        """Greedy BIMT swap: Δ(i<->j) = 2[(AD)_ij + (AD)_ji - (AD)_ii - (AD)_jj + 2 a_ij d_ij] with A = |W|+|W|^T."""
        w = np.abs(self.model.cell.effective_recurrent().numpy()).astype(np.float64)
        a = w + w.T
        np.fill_diagonal(a, 0.0)
        c = self.coords.numpy()
        for i in self.rng.permutation(len(c))[: self.swaps_per_epoch]:
            d = pairwise(c.astype(np.float64))
            ad = a @ d
            delta = 2 * (ad[i, :] + ad[:, i] - ad[i, i] - np.diag(ad) + 2 * a[i, :] * d[i, :])
            delta[i] = 0.0
            j = int(np.argmin(delta))
            if delta[j] < -1e-9:
                c[[i, j]] = c[[j, i]]
                self.n_swaps += 1
        self.coords.assign(c)

    # -------------------------------------------------------------- bookkeeping
    def set_coords(self, c):
        self.coords.assign(np.asarray(c, np.float32))

    def coords_numpy(self) -> np.ndarray:
        return self.coords.numpy().copy()

    def distance_numpy(self) -> np.ndarray:
        return self.distance().numpy()

    def io_nodes(self, n: int = 25):
        """Input/output neurons are fixed by their STARTING position (neuron identity)."""
        axis = self.dim - 1 if self.dim == 3 else 0
        order = np.argsort(self.coords0[:, axis], kind="stable")
        return np.sort(order[:n]), np.sort(order[-n:])

    def summary(self) -> dict:
        raw = pairwise(self.coords_numpy().astype(np.float64))
        off = ~np.eye(len(raw), dtype=bool)
        disp = np.linalg.norm(self.coords_numpy() - self.coords0, axis=1)
        return {"mode": self.mode, "kind": self.kind, "dim": self.dim, "shape": self.shape,
                "spacing": self.spacing, "distance_norm": self.norm, "n_nodes": len(raw),
                "dynamic_method": self.method, "coord_lr": self.lr, "open_epoch": self.open_epoch,
                "repulsion": self.rep, "min_dist": self.min_dist, "swaps_per_epoch": self.swaps_per_epoch,
                "n_swaps": self.n_swaps, "relayout_passes": self.relayout_passes,
                "mean_displacement": round(float(disp.mean()), 4), "max_displacement": round(float(disp.max()), 4),
                "mean_dist_raw": round(float(raw[off].mean()), 4), "max_dist_raw": round(float(raw.max()), 4),
                "min_dist_raw": round(float(raw[off].min()), 4)}
