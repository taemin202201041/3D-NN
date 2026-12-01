"""Neuron coordinates + distance matrix for the spatial penalty -- DYNAMIC version (PyTorch).

Neurons start on a grid (neighbour spacing 1) and move during training.
layout.dynamic.method
    position  coordinates are trainable (own Adam, lr coord_lr), clipped to the box, + repulsion
              repulsion * sum_{i!=j} relu(min_dist - d_ij)^2 against collapse; frozen until `open_epoch`.
    swap      BIMT-style: after each epoch (from open_epoch) swap positions of neuron pairs when that lowers sum |W|*D.
    both      position + swap.
    relayout  train `open_epoch` epochs, rearrange ONCE (greedy swaps until none helps), then keep positions fixed.
Used by model.py / run.py:  distance(), extra_loss(), coord_params(), step(), on_epoch_end(epoch), set_coords(c),
coords_numpy(), io_nodes(), summary().
"""
from __future__ import annotations

import numpy as np
import torch


def make_coords(kind: str, shape: list[int], spacing: float, seed: int, n_clusters: int = 4) -> np.ndarray:
    dim, n = len(shape), int(np.prod(shape))
    hi = (np.asarray(shape) - 1) * spacing
    if kind == "grid":
        g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, dim)
        return g.astype(np.float64) * spacing
    if kind == "tetra":                  # opt-in: regular tetrahedron, close-packed lattice (every neighbour at distance `spacing`)
        return tetra_coords(n, spacing)
    if kind == "tetra_clusters":         # opt-in: 4 clusters of n/4 neurons, one at each vertex of a regular tetrahedron
        return tetra_cluster_coords(n, spacing)
    rng = np.random.default_rng(seed)
    if kind == "random":
        return rng.uniform(0, hi, size=(n, dim))
    if kind == "cluster":
        centers = rng.uniform(0, hi, size=(n_clusters, dim))
        return np.clip(centers[np.arange(n) % n_clusters] + rng.normal(0, 0.5 * spacing, size=(n, dim)), 0, hi)
    raise ValueError(f"unknown layout.kind {kind}")


def tetra_coords(n: int, spacing: float = 1.0) -> np.ndarray:
    """n points on the sites of a regular tetrahedral (close-packed) lattice: layer l from the bottom is a triangle of side L-l,
    stacked at height sqrt(2/3) over the centres of the triangles below.  The smallest tetrahedron with >= n sites is used and the
    surplus sites are removed evenly (every k-th site), so the overall shape stays a regular tetrahedron."""
    L = 1
    while L * (L + 1) * (L + 2) // 6 < n:
        L += 1
    pts = []
    for l in range(L):
        side = L - l
        for j in range(side):
            for i in range(side - j):
                pts.append((i + j / 2 + l / 2, j * np.sqrt(3) / 2 + l * np.sqrt(3) / 6, l * np.sqrt(2 / 3)))
    pts = np.asarray(pts, np.float64)
    extra = len(pts) - n
    if extra:
        drop = np.round(np.linspace(0, len(pts) - 1, extra + 2)[1:-1]).astype(int)
        pts = np.delete(pts, drop, axis=0)
    return pts * spacing


TETRA_EDGE = 6.0                         # vertex distance of the tetra_clusters start (in units of `spacing`)


def tetra_vertices(spacing: float = 1.0) -> np.ndarray:
    L = TETRA_EDGE * spacing
    return np.array([[0, 0, 0], [L, 0, 0], [L / 2, L * np.sqrt(3) / 2, 0], [L / 2, L * np.sqrt(3) / 6, L * np.sqrt(2 / 3)]], np.float64)


def tetra_cluster_coords(n: int, spacing: float = 1.0) -> np.ndarray:
    """n = 4 m neurons: neuron i belongs to cluster i // m and sits on a small cubic block (spacing apart) centred on vertex i // m"""
    m = n // 4
    if m * 4 != n:
        raise ValueError("tetra_clusters needs units divisible by 4")
    k = 1
    while k ** 3 < m:
        k += 1
    g = np.stack(np.meshgrid(*[np.arange(k)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float64)
    g = g[np.argsort(((g - (k - 1) / 2) ** 2).sum(1), kind="stable")][:m]          # the m sites closest to the block centre
    g = (g - g.mean(0)) * spacing
    return np.concatenate([v + g for v in tetra_vertices(spacing)])


def pairwise(c: np.ndarray) -> np.ndarray:
    return np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))


class Geometry:
    mode = "dynamic"

    def __init__(self, cfg: dict, device="cpu"):
        lay, dyn = cfg["layout"], cfg["layout"]["dynamic"]
        self.dim = int(lay["dim"])
        self.shape = list(lay["shape"][str(self.dim)])
        n = int(np.prod(self.shape))
        if n != cfg["model"]["units"]:
            raise ValueError(f"layout {self.shape} has {n} nodes, model.units={cfg['model']['units']}")
        self.kind, self.spacing, self.norm = lay["kind"], float(lay["spacing"]), lay["distance_norm"]
        self.method, self.open_epoch = dyn["method"], int(dyn["open_epoch"])
        self.lr, self.rep, self.min_dist = float(dyn["coord_lr"]), float(dyn["repulsion"]), float(dyn["min_dist"])
        self.swaps_per_epoch = int(dyn.get("swaps_per_epoch", 10))
        self.coords0 = make_coords(self.kind, self.shape, self.spacing, lay.get("seed", 0)).astype(np.float32)
        self.hi = torch.tensor((np.asarray(self.shape) - 1) * self.spacing, dtype=torch.float32, device=device)
        if self.kind in ("tetra", "tetra_clusters"):   # the box the coordinates may move in = the bounding box of the start
            self.lo_box = self.coords0.min(0)
            self.coords0 = (self.coords0 - self.lo_box).astype(np.float32)
            self.hi = torch.tensor(self.coords0.max(0), dtype=torch.float32, device=device)
        self.cluster_every = int(dyn.get("cluster_every", 10))          # opt-in methods "cluster" / "position_cluster"
        self.cluster_mode = dyn.get("cluster_mode", "pack")             # "pack" | "spectral"
        self.cluster_source = dyn.get("cluster_source", "weights")      # "weights" (communities of |W|) | "soft" (the learned soft module assignment of the model)
        self.n_cluster = 0
        self.trainable = self.method in ("position", "both", "position_cluster", "position_role")
        # opt-in method "vector_swap": positions stay on their sites; the gradient of the loss w.r.t. each position (where the neuron
        # "wants" to move) is summed over the epoch, and a neuron of cluster A pulled towards cluster B swaps with a neuron of B pulled towards A
        self.vswap = self.method == "vector_swap"
        self.vswap_thr = float(dyn.get("vswap_threshold", 0.5))
        # opt-in method "role_swap": positions stay on their sites; after every epoch run.fit sets self.roles [8 categories, n] = how much
        # each neuron matters for each question category (first-order effect of silencing it); a neuron whose role is closer to the mean role
        # of another cluster swaps with a neuron of that cluster in the opposite situation; the number of swaps per epoch falls to 0 at the end
        self.rswap = self.method in ("role_swap", "position_role")   # position_role = learned positions + role swap after every epoch
        self.roles = None
        self.total_epochs = int(cfg["train"]["epochs"])
        self.rswap_min_gain = float(dyn.get("rswap_min_gain", 0.02))
        self.coords = torch.nn.Parameter(torch.tensor(self.coords0, device=device), requires_grad=self.trainable or self.vswap)
        self.desire = np.zeros_like(self.coords0, dtype=np.float64)
        self.flows = np.zeros((4, 4), int)
        self.opt = torch.optim.Adam([self.coords], lr=self.lr) if self.trainable else None
        self.offdiag = 1.0 - torch.eye(n, device=device)
        self.is_open = False
        self.model, self.n_swaps, self.relayout_passes = None, 0, 0
        self.rng = np.random.default_rng(int(cfg["seed"]))

    def attach(self, model):
        self.model = model

    def coord_params(self):
        return [self.coords] if self.trainable else []

    def _raw(self):
        d = self.coords[:, None, :] - self.coords[None, :, :]
        return torch.sqrt((d * d).sum(-1) + 1e-12) * self.offdiag

    def distance(self):
        d = self._raw()
        return d / (d.sum() / self.offdiag.sum()) if self.norm == "mean1" else d

    def extra_loss(self):
        if not self.trainable or self.rep == 0:
            return torch.zeros((), device=self.coords.device)
        return self.rep * (torch.relu(self.min_dist - self._raw()) ** 2 * self.offdiag).sum()

    @torch.no_grad()
    def step(self):
        """call after backward(): move the coordinates (only once open)"""
        if self.vswap and self.coords.grad is not None:
            self.desire -= self.coords.grad.detach().cpu().numpy().astype(np.float64)
        if self.trainable and self.is_open and self.coords.grad is not None:
            self.opt.step()
            self.coords.copy_(torch.max(torch.min(self.coords, self.hi), torch.zeros_like(self.hi)))
        self.coords.grad = None

    def on_epoch_end(self, epoch: int):
        if self.method in ("cluster", "position_cluster"):
            if epoch + 1 >= self.open_epoch:
                self.is_open = True
                if self.model is not None and (epoch + 1 - self.open_epoch) % self.cluster_every == 0:
                    self._cluster()
            return
        if self.method == "relayout":
            if epoch + 1 == self.open_epoch and self.model is not None:
                self._relayout()
            return
        if self.rswap:
            if epoch + 1 >= self.open_epoch and self.roles is not None:
                self.is_open = True
                self._role_swap(epoch)
            return
        if self.vswap:
            if epoch + 1 >= self.open_epoch:
                self.is_open = True
                self._vector_swap()
            self.desire[:] = 0.0
            return
        if epoch + 1 >= self.open_epoch:
            self.is_open = True
            if self.method in ("swap", "both") and self.model is not None:
                self._swap()

    def region_of(self, c: np.ndarray) -> np.ndarray:
        """index of the start cluster whose vertex is nearest (the 'space' of each cluster)"""
        v = tetra_vertices(self.spacing) - self.lo_box
        return np.argmin(((c[:, None, :] - v[None]) ** 2).sum(-1), 1)

    def _vector_swap(self):
        c = self.coords_numpy().astype(np.float64)
        v = tetra_vertices(self.spacing) - self.lo_box
        reg = self.region_of(c)
        d = self.desire
        dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        # cos between the pull of neuron i and the direction from i to the vertex of every cluster
        to = v[None, :, :] - c[:, None, :]
        to = to / (np.linalg.norm(to, axis=2, keepdims=True) + 1e-12)
        cos = (dn[:, None, :] * to).sum(-1)                                       # [n, 4]
        used, done = set(), 0
        pairs = []
        for A in range(4):
            for B in range(A + 1, 4):
                la = [i for i in np.argsort(-cos[:, B]) if reg[i] == A and cos[i, B] > self.vswap_thr]
                lb = [j for j in np.argsort(-cos[:, A]) if reg[j] == B and cos[j, A] > self.vswap_thr]
                for i, j in zip(la, lb):
                    pairs.append((cos[i, B] + cos[j, A], i, j, A, B))
        for _, i, j, A, B in sorted(pairs, reverse=True):
            if done >= self.swaps_per_epoch or i in used or j in used:
                continue
            c[[i, j]] = c[[j, i]]
            used.update((i, j))
            self.flows[A, B] += 1
            self.flows[B, A] += 1
            done += 1
        self.n_swaps += done
        self.set_coords(c)

    def _role_swap(self, epoch: int):
        c = self.coords_numpy().astype(np.float64)
        reg = self.region_of(c)
        R = np.asarray(self.roles, np.float64).T                                  # [n, 8]
        tot = R.sum(1)
        active = tot > 1e-3 * tot.max()
        Rn = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-12)
        cent = np.stack([Rn[(reg == k) & active].mean(0) if ((reg == k) & active).any() else np.zeros(R.shape[1]) for k in range(4)])
        cent = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12)
        sim = Rn @ cent.T                                                         # [n, 4] role similarity to each cluster
        cap = int(np.ceil(self.swaps_per_epoch * max(0.0, 1.0 - epoch / self.total_epochs)))
        pairs = []
        for A in range(4):
            for B in range(A + 1, 4):
                ia = np.where((reg == A) & active)[0]
                jb = np.where((reg == B) & active)[0]
                if not len(ia) or not len(jb):
                    continue
                g = (sim[ia, B] - sim[ia, A])[:, None] + (sim[jb, A] - sim[jb, B])[None, :]
                for a, b in zip(*np.where(g > self.rswap_min_gain)):
                    pairs.append((g[a, b], ia[a], jb[b], A, B))
        used, done = set(), 0
        for _, i, j, A, B in sorted(pairs, reverse=True):
            if done >= cap:
                break
            if i in used or j in used:
                continue
            c[[i, j]] = c[[j, i]]
            used.update((i, j))
            self.flows[A, B] += 1
            self.flows[B, A] += 1
            done += 1
            if self.opt is not None:                                          # learned positions: the Adam moments move with the position
                st = self.opt.state.get(self.coords, {})
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in st:
                        st[key][[i, j]] = st[key][[j, i]]
        self.n_swaps += done
        self.set_coords(c)

    def _cluster(self):
        """find communities in |W| (or take the learned soft modules) and pack each community into neighbouring grid slots"""
        from clustering import communities, layout_from_labels
        w = np.abs(self.model.core.effective_recurrent().detach().cpu().numpy()).astype(np.float64)
        a = w + w.T
        np.fill_diagonal(a, 0.0)
        labels = None
        if self.cluster_source == "soft" and hasattr(self.model, "module_labels"):
            labels = self.model.module_labels()
        if labels is None:
            labels, _ = communities(a)
        self.set_coords(layout_from_labels(np.asarray(labels), a, self.coords0.astype(np.float64), self.cluster_mode))
        self.n_cluster += 1

    def _relayout(self, max_passes: int = 30):
        for p in range(max_passes):
            before, keep = self.n_swaps, self.swaps_per_epoch
            self.swaps_per_epoch = len(self.coords0)
            self._swap()
            self.swaps_per_epoch = keep
            if self.n_swaps == before:
                break
        self.relayout_passes = p + 1

    def _swap(self):
        """Greedy BIMT swap: delta(i<->j) = 2[(AD)_ij + (AD)_ji - (AD)_ii - (AD)_jj + 2 a_ij d_ij], A = |W|+|W|^T."""
        w = np.abs(self.model.core.effective_recurrent().detach().cpu().numpy()).astype(np.float64)
        a = w + w.T
        np.fill_diagonal(a, 0.0)
        c = self.coords_numpy()
        for i in self.rng.permutation(len(c))[: self.swaps_per_epoch]:
            d = pairwise(c.astype(np.float64))
            ad = a @ d
            delta = 2 * (ad[i, :] + ad[:, i] - ad[i, i] - np.diag(ad) + 2 * a[i, :] * d[i, :])
            delta[i] = 0.0
            j = int(np.argmin(delta))
            if delta[j] < -1e-9:
                c[[i, j]] = c[[j, i]]
                self.n_swaps += 1
        self.set_coords(c)

    @torch.no_grad()
    def set_coords(self, c):
        self.coords.copy_(torch.as_tensor(np.asarray(c, np.float32)))

    def coords_numpy(self) -> np.ndarray:
        return self.coords.detach().cpu().numpy().copy()

    def distance_numpy(self) -> np.ndarray:
        with torch.no_grad():
            return self.distance().cpu().numpy()

    def io_nodes(self, n: int = 25):
        """Input/output neurons are fixed by their STARTING position (neuron identity)."""
        order = np.argsort(self.coords0[:, self.dim - 1 if self.dim == 3 else 0], kind="stable")
        return np.sort(order[:n]), np.sort(order[-n:])

    def summary(self) -> dict:
        raw = pairwise(self.coords_numpy().astype(np.float64))
        off = ~np.eye(len(raw), dtype=bool)
        disp = np.linalg.norm(self.coords_numpy() - self.coords0, axis=1)
        return {"mode": self.mode, "kind": self.kind, "dim": self.dim, "shape": self.shape, "spacing": self.spacing,
                "distance_norm": self.norm, "n_nodes": len(raw), "dynamic_method": self.method, "coord_lr": self.lr,
                "open_epoch": self.open_epoch, "repulsion": self.rep, "min_dist": self.min_dist,
                "swaps_per_epoch": self.swaps_per_epoch, "n_swaps": self.n_swaps,
                "relayout_passes": self.relayout_passes, "n_cluster": self.n_cluster, "cluster_swaps": self.flows.tolist() if (self.vswap or self.rswap) else None,
                "mean_displacement": round(float(disp.mean()), 4), "max_displacement": round(float(disp.max()), 4),
                "mean_dist_raw": round(float(raw[off].mean()), 4), "max_dist_raw": round(float(raw.max()), 4),
                "min_dist_raw": round(float(raw[off].min()), 4)}
