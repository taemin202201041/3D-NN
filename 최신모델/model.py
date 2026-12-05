"""v2 model (PyTorch): frozen question-conditioned slot encoder + exchangeable core + readout.

Principles from the teammate baseline spec (11/27); code written here. See 02_문서/02_모델_명세.md.

    encoder  : slot table [B, 38, 12, 26] + question ids [B, 48] -> x [B, 38, 728] (video 128 ; qv 600)
    core     : pool | sernn | lstm  -> h [B, 100]
    readout  : Linear(100 -> 23) + answer mask

Static modularity factors (our study) live in the seRNN core: layout (grid / cluster / tetra), connection
topology (full / gateway), type-region input, input-output separation, inter-cluster distance scale,
question gates and per-cluster auxiliary tasks.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

N_CLASSES = 23
# answer groups (count, exist, color, shape, material, choice) -> allowed classes
_CL = ["yes", "no", "0", "1", "2", "3", "4", "5", "cube", "sphere", "cylinder", "gray", "red", "blue", "green",
       "brown", "cyan", "purple", "yellow", "rubber", "metal", "correct", "wrong"]
_GROUPS = [["0", "1", "2", "3", "4", "5"], ["yes", "no"], _CL[11:19], _CL[8:11], _CL[19:21], ["correct", "wrong"]]
ALLOWED = torch.tensor([[1.0 if c in g else 0.0 for c in _CL] for g in _GROUPS])


# ---------------------------------------------------------------------- coordinates
def make_coords(kind: str, dim: int, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """-> coords [n, dim], cluster label [n]. 4 clusters, except cube8 / grid8 (8 clusters)."""
    rng = np.random.default_rng(seed)
    if kind == "grid":
        shape = {2: {64: (8, 8), 100: (10, 10), 256: (16, 16)}, 3: {64: (4, 4, 4), 100: (5, 5, 4), 256: (8, 8, 4)}}[dim][n]
        c = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, dim).astype(float)
        return c, kmeans(c, 4)
    if kind == "cluster":           # v1 S1: 4 random centres, Gaussian spread 0.5
        side = {2: {64: (8, 8), 100: (10, 10), 256: (16, 16)}, 3: {64: (4, 4, 4), 100: (5, 5, 4), 256: (8, 8, 4)}}[dim][n]
        hi = np.array(side, float) - 1
        centers = rng.uniform(0, hi, size=(4, dim))
        lab = np.arange(n) % 4
        c = np.clip(centers[lab] + rng.normal(0, 0.5, size=(n, dim)), 0, hi)
        return c, lab
    if kind == "grid8":             # 5x5x4 grid split into 8 spatial clusters (k-means)
        c, _ = make_coords("grid", dim, n, seed)
        return c, kmeans(c, 8)
    if kind == "cube8":             # 8 clusters at the corners of a cube (side 6): 13,13,13,13,12,12,12,12 nodes
        assert n == 100
        if dim == 3:
            v = np.array([[x, y, z] for x in (0, 6) for y in (0, 6) for z in (0, 6)], float)
            block = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
        else:                       # 2D: 2 x 4 corners, spacing 6
            v = np.array([[x, y] for x in (0, 6) for y in (0, 6, 12, 18)], float)
            block = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 2, indexing="ij"), -1).reshape(-1, 2).astype(float)
        block = block[np.argsort((block ** 2).sum(1), kind="stable")]
        sizes = [13] * 4 + [12] * 4
        c = np.concatenate([vi + block[:k] for vi, k in zip(v, sizes)])
        c -= c.min(0)
        return c, np.repeat(np.arange(8), sizes)
    if kind == "tetra":             # teammate (100 nodes only)
        assert n == 100, "tetra layout needs 100 units"  # teammate: 25 nodes around each vertex of a tetrahedron (edge 6)
        if dim == 3:
            v = np.array([[0, 0, 0], [6, 0, 0], [3, 6 * math.sqrt(3) / 2, 0], [3, 6 * math.sqrt(3) / 6, 6 * math.sqrt(2 / 3)]])
            block = np.stack(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing="ij"), -1).reshape(-1, 3).astype(float)
        else:                       # 2D analogue: 4 corners of a square (side 6), 25 nodes = 5x5 block each
            v = np.array([[0, 0], [6, 0], [0, 6], [6, 6]], float)
            block = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 2, indexing="ij"), -1).reshape(-1, 2).astype(float)
        block = block[np.argsort((block ** 2).sum(1), kind="stable")[:25]]
        c = np.concatenate([vi + block for vi in v])
        c -= c.min(0)
        return c, np.repeat(np.arange(4), 25)
    raise ValueError(kind)


def kmeans(c: np.ndarray, k: int, iters: int = 50) -> np.ndarray:
    rng = np.random.default_rng(0)
    cen = c[rng.choice(len(c), k, replace=False)]
    lab = np.zeros(len(c), int)
    for _ in range(iters):
        new = ((c[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        if (new == lab).all() and _:
            break
        lab = new
        cen = np.stack([c[lab == j].mean(0) if (lab == j).any() else cen[j] for j in range(k)])
    return lab


def distance(coords: np.ndarray, labels: np.ndarray, inter_scale: float = 1.0, power: float = 1.0,
             power_between: float | None = None) -> np.ndarray:
    d0 = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    d = d0 ** power                                                          # 12/02 T1: power 2 = squared distance
    if power_between is not None:   # 12/02 PB: pairs in different clusters use their own power (e.g. 2), same cluster keeps `power`
        d = np.where(labels[:, None] != labels[None], d0 ** power_between, d)
    if inter_scale != 1.0:          # teammate k4 D: edges between clusters cost more
        d = np.where(labels[:, None] != labels[None], d * inter_scale, d)
    off = ~np.eye(len(d), dtype=bool)
    return (d / d[off].mean()).astype(np.float32)


def topology(kind: str, coords, labels, gateways: int = 2) -> np.ndarray:
    n = len(coords)
    if kind == "full":
        return np.ones((n, n), np.float32)
    same = (labels[:, None] == labels[None]).astype(np.float32)
    if kind == "gateway":           # v1 S2: modules + gateway nodes fully connected between modules
        gates = []
        k = int(labels.max()) + 1
        cen = np.stack([coords[labels == j].mean(0) for j in range(k)])
        for j in range(k):
            mem = np.flatnonzero(labels == j)
            others = np.delete(cen, j, 0).mean(0)
            gates += mem[np.argsort(((coords[mem] - others) ** 2).sum(1))[:gateways]].tolist()
        same[np.ix_(gates, gates)] = 1.0
        return same
    raise ValueError(kind)


# ---------------------------------------------------------------------- encoder
class Encoder(nn.Module):
    """Question-conditioned slot encoder. Parameter names (qemb, slotq, wproj, tokconv) are the ones
    copied and frozen in stage 2."""

    def __init__(self, n_tokens: int, attr_ids: list[int], sep: int, slot_f: int = 26, slot_mode: str = "pool"):
        super().__init__()
        self.sep = sep
        # 12/01 H1: "pool" = sum + max over the 12 slots (128, object identity lost);
        #           "both" = that 128 + every slot's 64 kept in place (12 x 64 = 768) -> 896
        assert slot_mode in ("pool", "both"), slot_mode
        self.slot_mode = slot_mode
        self.d_video = 128 if slot_mode == "pool" else 128 + 12 * 64
        self.qemb = nn.Embedding(n_tokens, 300, padding_idx=0)
        self.wproj = nn.Linear(300, 32, bias=False)
        self.tokconv = nn.Conv1d(1, 8, 3, padding=1)
        d_local = slot_f + 2 + 32 + 64 + 16                   # 140; qv (600) enters through slotq_q
        self.slotq_local = nn.Linear(d_local, 64)              # first layer of the 740 -> 64 MLP, split so
        self.slotq_q = nn.Linear(600, 64, bias=False)          # the qv part is computed once per sample
        self.slotq_2 = nn.Linear(64, 64)
        self.register_buffer("attr_ids", torch.tensor(attr_ids, dtype=torch.long))

    def forward(self, slots, q):
        """slots [B, T, 12, 26] (stream 0 = slots 0-5, stream 1 = 6-11), q [B, L] -> x [B, T, 728], qv."""
        B, T, S, _ = slots.shape
        e = self.qemb(q)                                       # [B, L, 300]
        valid = (q != 0).float()
        after = (torch.cumsum((q == self.sep).float(), 1) > 0).float()
        m_q = valid * (1 - after)
        m_c = valid * after * (q != self.sep).float()
        mq = (e * m_q[..., None]).sum(1) / m_q.sum(1, keepdim=True).clamp(min=1)
        mc = (e * m_c[..., None]).sum(1) / m_c.sum(1, keepdim=True).clamp(min=1)
        qv = torch.cat([mq, mc], -1)                           # [B, 600]
        names = self.qemb(self.attr_ids)                       # [13, 300]
        attr = slots[..., 13:26]                               # [B, T, S, 13]
        wv = self.wproj(attr @ names)                          # [B, T, S, 32]
        pq, pc = self.wproj(mq), self.wproj(mc)
        prod = torch.cat([wv * pq[:, None, None], wv * pc[:, None, None]], -1)   # 64
        # phrase matching: slot attribute vector (max over time) . projected word embedding per position
        sv = self.wproj(attr.amax(1) @ names)                  # [B, S, 32]
        sim = torch.einsum("bsd,bld->bsl", sv, self.wproj(e))  # [B, S, L]
        L = q.shape[1]
        conv = self.tokconv(sim.reshape(B * S, 1, L)).reshape(B, S, 8, L)
        neg = -1e4
        tq = (conv + (1 - m_q)[:, None, None] * neg).amax(-1).clamp(min=-50)
        tc = (conv + (1 - m_c)[:, None, None] * neg).amax(-1).clamp(min=-50)
        tc = tc * (m_c.sum(1) > 0).float()[:, None, None]
        tok = torch.cat([tq, tc], -1)                          # [B, S, 16]
        stream = torch.zeros(B, T, S, 2, device=slots.device)
        stream[:, :, :S // 2, 0] = 1
        stream[:, :, S // 2:, 1] = 1
        local = torch.cat([slots, stream, wv, prod, tok[:, None].expand(B, T, S, 16)], -1)
        h = Fn.relu(self.slotq_local(local) + self.slotq_q(qv)[:, None, None])
        h = Fn.relu(self.slotq_2(h)) * slots[..., 4:5]         # empty slots -> 0
        video = torch.cat([h.sum(2), h.amax(2)], -1)           # [B, T, 128]
        if self.slot_mode == "both":                           # + slots side by side (stream 0 objects 1-6, stream 1 objects 1-6)
            video = torch.cat([video, h.reshape(B, T, S * 64)], -1)            # [B, T, 896]
        x = torch.cat([video, qv[:, None].expand(B, T, 600)], -1)   # [B, T, 728] or [B, T, 1496]
        self.last = {"h": h, "tok": tok}                       # 12/02 E1-E5: per-slot output for ObjExtra
        return x, qv


# ---------------------------------------------------------------------- 12/02 object-wise extra inputs
class ObjExtra(nn.Module):
    """Extra core inputs built from the frozen encoder's per-slot output h [B, T, 12, 64]
    (slots 0-5 = stream 0 objects in order of appearance, 6-11 = stream 1 = same objects with the removed one zeroed,
    only for counterfactual questions). The pooled 128 + question 600 stay as before; these come after them.
      feat "concat": all 12 slots side by side (768)
      feat "s0rm"  : stream-0 slots (384) + the removed object's vector (64) + pooled(stream 0) - pooled(stream 1) (128) = 576
      feat "attn"  : question-driven attention over the present slots, `heads` heads x 64
      sort         : order the objects by their match with the question (phrase match, question part), empty last
      pair         : relation feature of the 15 stream-0 object pairs (h_i + h_j, h_i * h_j, |dx|, |dy|, distance,
                     relative speed) -> 64 -> sum + max over present pairs (128)"""

    def __init__(self, cfg_obj: dict):
        super().__init__()
        self.feat = cfg_obj.get("feat", "concat")
        self.sort = bool(cfg_obj.get("sort", False))
        self.pair = bool(cfg_obj.get("pair", False))
        self.heads = int(cfg_obj.get("heads", 4))
        if self.feat == "attn":
            self.qproj = nn.Linear(600, self.heads * 64)
        if self.pair:
            self.pmlp = nn.Sequential(nn.Linear(64 + 64 + 4, 64), nn.ReLU())
            ii = [i for i in range(6) for j in range(i + 1, 6)]
            jj = [j for i in range(6) for j in range(i + 1, 6)]
            self.register_buffer("pi", torch.tensor(ii)); self.register_buffer("pj", torch.tensor(jj))
        self.dim = {"concat": 768, "s0rm": 576, "attn": self.heads * 64}[self.feat] + (128 if self.pair else 0)

    @staticmethod
    def _pool(h, pres):                                        # sum + max over slots, empty slots excluded
        return torch.cat([h.sum(2), (h - (1 - pres) * 1e4).amax(2).clamp(min=0.0)], -1)

    def forward(self, h, tok, slots, qv):
        B, T, S, _ = h.shape
        pres = (slots[..., 4:5] > 0).float()                   # [B, T, 12, 1]
        h0, h1, p0, p1, x0 = h[:, :, :6], h[:, :, 6:], pres[:, :, :6], pres[:, :, 6:], slots[:, :, :6]
        if self.sort:
            rel = tok[:, :6, :8].amax(-1)                       # [B, 6] match with the question part
            seen = p0[..., 0].amax(1) > 0                       # [B, 6] object present at some step
            rel = torch.where(seen, rel, torch.full_like(rel, -1e9))
            order = rel.argsort(-1, descending=True)            # [B, 6]
            idx = order[:, None, :, None]
            take = lambda z: torch.gather(z, 2, idx.expand(B, T, 6, z.shape[-1]))
            h0, h1, p0, p1, x0 = take(h0), take(h1), take(p0), take(p1), take(x0)
        out = []
        if self.feat == "concat":
            out.append(torch.cat([h0, h1], 2).reshape(B, T, 12 * 64))
        elif self.feat == "s0rm":
            is_cf = (p1.amax((1, 2, 3)) > 0).float()[:, None, None]                     # stream 1 is filled only for cf
            removed = ((p0.amax(1) > 0) & (p1.amax(1) == 0)).float()[:, None] * is_cf[..., None]   # [B, 1, 6, 1]
            out += [h0.reshape(B, T, 6 * 64), (h0 * removed).sum(2),
                    (self._pool(h0, p0) - self._pool(h1, p1)) * is_cf]
        else:                                                   # attn
            q = self.qproj(qv).view(B, self.heads, 64)
            sc = torch.einsum("btsd,bhd->btsh", h, q) / 8.0
            sc = sc.masked_fill(pres == 0, -1e4)
            a = torch.softmax(sc, 2)
            out.append(torch.einsum("btsh,btsd->bthd", a, h).reshape(B, T, self.heads * 64))
        if self.pair:
            hi, hj = h0[:, :, self.pi], h0[:, :, self.pj]
            xi, xj = x0[:, :, self.pi], x0[:, :, self.pj]
            dxy = (xi[..., 0:2] - xj[..., 0:2]).abs()
            dist = dxy.norm(dim=-1, keepdim=True)
            rv = (xi[..., 2:4] - xj[..., 2:4]).norm(dim=-1, keepdim=True)
            hp = self.pmlp(torch.cat([hi + hj, hi * hj, dxy, dist, rv], -1))
            pm = p0[:, :, self.pi] * p0[:, :, self.pj]
            out.append(self._pool(hp * pm, pm))
        return torch.cat(out, -1)


# ---------------------------------------------------------------------- cores
class PoolCore(nn.Module):
    """Stage 1: no recurrence. [mean_t x ; max_t x] -> 100 -> 100."""

    def __init__(self, d_in, units=100):
        super().__init__()
        self.l1, self.l2 = nn.Linear(2 * d_in, units), nn.Linear(units, units)

    def forward(self, x, extra=None):
        return Fn.relu(self.l2(Fn.relu(self.l1(torch.cat([x.mean(1), x.amax(1)], -1))))), {}


class LSTMCore(nn.Module):
    def __init__(self, d_in, units=100):
        super().__init__()
        self.lstm = nn.LSTM(d_in, units, batch_first=True)

    def forward(self, x, extra=None):
        out, _ = self.lstm(x)
        return out[:, -1], {"seq": out}


class SeRNNCore(nn.Module):
    """u_t = x_t (K ⊙ Min) + b ; new = act(u_t + h_{t-1} (W ⊙ M)) ; h_t = (1-a) h_{t-1} + a new."""

    def __init__(self, d_in, cfg: dict, seed: int):
        super().__init__()
        m = cfg["model"]
        n = m["units"]
        self.units, self.leak = n, float(m.get("leak", 0.5))
        self.act = {"relu": Fn.relu, "tanh": torch.tanh, "leaky_relu": lambda z: Fn.leaky_relu(z, 0.01)}[m.get("activation", "relu")]
        lay = cfg["layout"]
        if lay["kind"] == "explicit":                          # 12/05 R5: coordinates and clusters given in the config
            coords = np.asarray(lay["coords"], dtype=float)      # (e.g. the final layout of a trained run), kept fixed
            labels = np.unique(np.asarray(lay["labels"]), return_inverse=True)[1].astype(int)
            assert coords.shape == (n, lay["dim"]) and len(labels) == n
        else:
            coords, labels = make_coords(lay["kind"], lay["dim"], n, lay.get("seed", 0))
        self.labels = labels                                   # node identity -> cluster at the start (masks use this)
        self.k = int(labels.max()) + 1                         # number of clusters (4, or 8 for cube8 / grid8)
        self.inter = float(m.get("inter_cluster_scale", 1.0))
        self.dpow = float(m.get("dist_power", 1.0))            # 12/02 T1 (teammate E-2-1-1): squared distance cost
        pb = m.get("dist_power_between")                         # 12/02 PB: power only for pairs in different clusters
        self.dpow_b = None if pb is None else float(pb)
        # 11/30 user idea: position alone shapes the network. dist_atten = lambda > 0 multiplies every recurrent
        # weight by exp(-distance / lambda) (distances normalised to mean 1); used with gamma = 0, so nothing
        # pushes nodes to switch off, and moving a node next to related nodes strengthens its links.
        self.atten = float(m.get("dist_atten", 0.0))
        self.atten_self = m.get("atten_self")                 # None = self factor from distance 0 (largest)
        dyn = lay.get("dynamic", {})
        self.dyn = dyn.get("method", "fixed")                  # fixed | position | vector_swap | role_swap | cost_swap
        ct = torch.tensor(coords, dtype=torch.float32)
        if self.dyn in ("position", "vector_swap", "migrate", "cluster_merge", "coact"):  # coordinates carry a gradient (vector_swap only reads it;
            self.coord = nn.Parameter(ct)                      # migrate: learned only after the single-node moves)
        else:
            self.register_buffer("coord", ct)
        mg = float(dyn.get("box_margin", 0.0))                # cluster_merge: room to move clusters apart
        self.register_buffer("box_lo", ct.min(0).values.clone() - mg); self.register_buffer("box_hi", ct.max(0).values.clone() + mg)
        if self.dyn == "cluster_merge":                        # 12/02 B1: task overlap between clusters (k x k), measured during training
            self.register_buffer("ovl", torch.zeros(self.k, self.k))
        self.register_buffer("centers", torch.stack([ct[torch.tensor(labels == j)].mean(0) for j in range(self.k)]))
        self.register_buffer("D", torch.tensor(distance(coords, labels, self.inter, self.dpow, self.dpow_b)))
        if self.dyn == "coact":                                # 12/02 T4: activity correlation between nodes
            self.register_buffer("coact", torch.zeros(n, n))
        self.register_buffer("M", torch.tensor(topology(m.get("topology", "full"), coords, labels)))
        g = torch.Generator().manual_seed(seed)
        d_zero = int(m.get("obj_extra_dim", 0))                # 12/02 E1-E5: extra rows start at 0, so the run starts
        d_base = d_in - d_zero                                 # exactly like the model without them
        lim = math.sqrt(6 / (d_base + n))
        K0 = (torch.rand(d_base, n, generator=g) * 2 - 1) * lim
        # K must be registered before W: optimizer states in checkpoints follow the parameter order
        self.K = nn.Parameter(torch.cat([K0, torch.zeros(d_zero, n)]) if d_zero else K0)
        a = torch.randn(n, n, generator=g)
        qm, r = torch.linalg.qr(a)
        self.W = nn.Parameter(qm * torch.sign(torch.diagonal(r)))
        self.b = nn.Parameter(torch.zeros(n))
        self.register_buffer("node_mask", torch.ones(n))       # lesion analysis
        self.register_buffer("gain", torch.ones(n))
        # input-output separation (teammate k4 A): video -> cluster 0, question -> cluster 1, read from cluster 3
        self.io_sep = bool(m.get("io_separation", False))
        min_ = torch.ones(d_in, n)
        if self.io_sep:
            min_[:128] = torch.tensor(labels == 0, dtype=torch.float32)
            min_[128:728] = torch.tensor(labels == 1, dtype=torch.float32)
        tin = m.get("type_input", "none")                      # S3: type one-hot rows only reach region t
        row = 728
        if tin != "none":
            if tin == "regions":
                for t in range(4):
                    min_[row + t] = torch.tensor(labels == t, dtype=torch.float32)
            row += 4
        cin = m.get("category_input", "none")                  # 8 categories (5 descriptive subtypes + 3 MC types)
        if cin == "regions":                                   # category c reaches cluster c only (needs 8 clusters)
            assert self.k == 8, "category_input=regions needs an 8-cluster layout"
            for c in range(8):
                min_[row + c] = torch.tensor(labels == c, dtype=torch.float32)
        self.register_buffer("Min", min_)
        self.register_buffer("out_mask", torch.tensor(labels == 3, dtype=torch.float32) if self.io_sep else torch.ones(n))
        # question gates per cluster (teammate k4 B)
        self.gates = nn.Linear(600, self.k) if m.get("cluster_gates") else None
        if self.gates is not None:
            nn.init.constant_(self.gates.bias, 2.0)
        self.register_buffer("lab_t", torch.tensor(labels, dtype=torch.long))
        self.register_buffer("live", torch.zeros(()))          # migrate: 1 once coordinates are refined by gradient
        # 12/02 S1: self-connections cost like a link to the nearest other node (distance and communicability of that
        # pair). Without it the self distance is 0 and the communicability diagonal is removed, so W_ii is free.
        self.self_dist = m.get("self_dist")                    # None | "nearest"
        # 12/03 B: communicability variants. norm = seRNN (default). none = no C, flat factor. noself = C from |W|
        # without self-connections. raw = exp(|W|) without strength normalisation. none / raw are rescaled to the
        # mean of the default C (detached) so the overall penalty size, i.e. gamma, stays comparable.
        self.comm = m.get("comm", "norm")
        # 12/02 S2: memory rate per node is learned (leak_i = sigmoid(logit_i), starts at the fixed leak)
        if m.get("leak_learn"):
            self.leak_logit = nn.Parameter(torch.full((n,), math.log(self.leak / (1 - self.leak))))
        # 12/02 D4: revived nodes are exempt from the spatial penalty for a few epochs (grace = 0 while exempt)
        if (dyn.get("revive") or {}).get("grace"):
            self.register_buffer("grace", torch.ones(n))

    def w_eff(self):
        if self.atten > 0:                                     # relative: mean factor over node pairs = 1, so the
            f = torch.exp(-self.dist() / self.atten)           # overall weight scale is kept (near > 1, far < 1)
            off = ~torch.eye(len(f), dtype=torch.bool, device=f.device)
            f = f / f[off].mean()
            if self.atten_self is not None:                   # 12/01 H4: fixed factor for self-connections (default
                f = torch.where(off, f, torch.full_like(f, self.atten_self))  # would be the largest, ~2.5)
            return self.W * self.M * f
        return self.W * self.M

    # ---- coordinates (static: fixed; dynamic: position learning or swaps)
    @property
    def coords(self) -> np.ndarray:
        return self.coord.detach().cpu().numpy()

    def region_of(self) -> np.ndarray:
        """cluster = nearest starting cluster centre to the CURRENT position (teammate region_of)."""
        return torch.cdist(self.coord.detach(), self.centers).argmin(1).cpu().numpy()

    def dist(self):
        if isinstance(self.coord, nn.Parameter) and self.coord.requires_grad and self.moving():
            c = self.coord.detach() if self.dyn == "coact" else self.coord   # T4: coordinates move only by co-activation
            d0 = torch.cdist(c, c)
            d = d0 ** self.dpow
            if self.dpow_b is not None:
                d = torch.where(self.lab_t[:, None] != self.lab_t[None], d0 ** self.dpow_b, d)
            if self.inter != 1.0:
                d = torch.where(self.lab_t[:, None] != self.lab_t[None], d * self.inter, d)
            off = ~torch.eye(len(d), dtype=torch.bool, device=d.device)
            return d / d[off].mean()
        if self.dyn == "vector_swap":                          # gradient w.r.t. coordinates is read, not applied
            c = self.coord
            d = torch.cdist(c, c)
            off = ~torch.eye(len(d), dtype=torch.bool, device=d.device)
            return d / d[off].mean()
        return self.D

    def moving(self) -> bool:
        return self.dyn in ("position", "cluster_merge", "coact") or (self.dyn == "migrate" and bool(self.live))

    def refresh_distance(self):
        self.D.copy_(torch.tensor(distance(self.coords, self.labels, self.inter, self.dpow, self.dpow_b), device=self.D.device))

    def swap(self, i: int, j: int):
        with torch.no_grad():
            ci, cj = self.coord[i].clone(), self.coord[j].clone()
            self.coord[i], self.coord[j] = cj, ci
        self.refresh_distance()

    def repulsion(self, weight: float, min_dist: float):
        if not self.moving() or weight == 0:
            return self.W.new_zeros(())
        d = torch.cdist(self.coord, self.coord)
        iu = torch.triu_indices(len(d), len(d), 1, device=d.device)
        return weight * Fn.relu(min_dist - d[iu[0], iu[1]]).pow(2).sum()

    def clip_box(self):
        with torch.no_grad():
            self.coord.copy_(torch.max(torch.min(self.coord, self.box_hi), self.box_lo))

    def forward(self, x, extra=None):
        B, T, _ = x.shape
        U = x @ (self.K * self.Min) + self.b                   # [B, T, n] all steps at once
        W = self.w_eff()
        h = x.new_zeros(B, self.units)
        info = {}
        gate = None
        if self.gates is not None:
            gate = torch.sigmoid(self.gates(extra["qv"]))       # [B, k]
            info["gate"] = gate
            gate_n = gate[:, self.lab_t]                       # [B, n]
        seq = []
        for t in range(T):
            new = self.act(U[:, t] + h @ W)
            if gate is not None:
                new = new * gate_n
            lk = torch.sigmoid(self.leak_logit) if hasattr(self, "leak_logit") else self.leak
            h = (1 - lk) * h + lk * new
            h = h * self.node_mask * self.gain
            seq.append(h)
        info["seq"] = torch.stack(seq, 1)
        return h * self.out_mask, info

    def penalty(self, gamma: float, eps: float = 1e-6):
        if gamma == 0:
            return self.W.new_zeros(())
        a = self.w_eff().abs()
        s = torch.diag((a.sum(1) + eps) ** -0.5)
        c = torch.linalg.matrix_exp(s @ a @ s)
        c = c - torch.diag(torch.diagonal(c))
        if self.comm != "norm":
            off = ~torch.eye(len(a), dtype=torch.bool, device=a.device)
            ref = c[off].mean().detach()
            if self.comm == "none":
                c = torch.where(off, ref.expand_as(c), torch.zeros_like(c))
            elif self.comm == "noself":
                a0 = a * off
                s0 = torch.diag((a0.sum(1) + eps) ** -0.5)
                c = torch.linalg.matrix_exp(s0 @ a0 @ s0) * off
            elif self.comm == "raw":
                cr = torch.linalg.matrix_exp(a) * off
                c = cr * (ref / cr[off].mean().detach().clamp_min(1e-12))
            else:
                raise ValueError(self.comm)
        d = self.dist()
        if hasattr(self, "grace"):                             # D4: exempt rows and columns of nodes in grace
            a = a * self.grace[:, None] * self.grace[None]
        out = (a * d * c).sum()
        if self.self_dist == "nearest":                        # S1: |W_ii| x d(i, nearest) x c(i, nearest)
            nn_ = (d + torch.eye(len(d), device=d.device) * 1e9).argmin(1)
            ar = torch.arange(len(d), device=d.device)
            out = out + (torch.diagonal(a) * d[ar, nn_] * c[ar, nn_]).sum()
        return gamma * out


# ---------------------------------------------------------------------- full model
class Model(nn.Module):
    def __init__(self, cfg: dict, meta: dict, seed: int):
        super().__init__()
        m = cfg["model"]
        assert m["units"] == 100 or (m.get("core") == "lstm" and m.get("param_matched")),             "node count is fixed to 100 (11/28 decision); only the parameter-matched LSTM reference may differ (12/05)"
        self.enc = Encoder(meta["n_tokens"], meta["attr_word_ids"], meta["sep"], slot_mode=m.get("slot_mode", "pool"))
        self.type_input = m.get("type_input", "none") != "none"
        self.cat_input = m.get("category_input", "none") != "none"
        d_in = self.enc.d_video + 600 + (4 if self.type_input else 0) + (8 if self.cat_input else 0)
        self.objx = None                                       # 12/02 E1-E5 (own random stream, so every other
        if m.get("obj"):                                       # layer starts exactly as in the model without it)
            with torch.random.fork_rng():
                torch.manual_seed(int(seed) + 7919)
                self.objx = ObjExtra(m["obj"])
        self.d_base = d_in
        if self.objx is not None:
            d_in += self.objx.dim
            m["obj_extra_dim"] = self.objx.dim if m["obj"].get("zero_init", True) else 0
        cell = m.get("core", "sernn")
        self.core = {"pool": lambda: PoolCore(d_in, m["units"]), "lstm": lambda: LSTMCore(d_in, m["units"]),
                     "sernn": lambda: SeRNNCore(d_in, cfg, seed)}[cell]()
        if cell == "lstm" and m.get("obj_extra_dim"):          # 12/03 F1: E5 extra inputs start at 0 like the seRNN
            with torch.no_grad():
                self.core.lstm.weight_ih_l0[:, self.d_base:] = 0
        self.readout = nn.Linear(m["units"], N_CLASSES)
        self.noise = float(m.get("input_noise", 0.05))
        self.cfg_obj = m.get("obj") or {}
        self.register_buffer("allowed", ALLOWED)
        self.aux = None
        if m.get("aux_tasks") and cell == "sernn":            # teammate k4 C (simplified, see train.aux_targets)
            sizes = [int((self.core.labels == j).sum()) for j in range(4)]       # first 4 clusters
            self.aux = nn.ModuleList([nn.Linear(k, 1) for k in sizes])

    def forward(self, slots, q, qtype, agroup, pre=None):
        """pre = (video [B, T, 128], qv [B, 600]) from a frozen encoder (precompute.py) skips the encoder."""
        if pre is None:
            x, qv = self.enc(slots, q)
        else:
            video, qv = pre
            x = torch.cat([video, qv[:, None].expand(-1, video.shape[1], qv.shape[1])], -1)
        T = x.shape[1]
        if self.type_input:
            x = torch.cat([x, Fn.one_hot(qtype, 4).float()[:, None].expand(-1, T, 4)], -1)
        if self.cat_input:                                     # category = descriptive subtype (agroup 0-4) or 5 + MC type
            cat = torch.where(qtype == 0, agroup, qtype + 4)
            x = torch.cat([x, Fn.one_hot(cat, 8).float()[:, None].expand(-1, T, 8)], -1)
        if self.training and self.noise > 0:
            x = x + self.noise * torch.randn_like(x)
        if self.objx is not None:                              # extra inputs after the usual ones (noise-free unless asked)
            assert pre is None, "object-wise extra inputs need the encoder run (no precomputed features)"
            ex = self.objx(self.enc.last["h"], self.enc.last["tok"], slots, qv)
            if self.training and self.noise > 0 and self.cfg_obj.get("noise_extra", False):
                ex = ex + self.noise * torch.randn_like(ex)
            x = torch.cat([x, ex], -1)
        h, info = self.core(x, {"qv": qv})
        logits = self.readout(h) + (self.allowed[agroup] - 1) * 1e9
        return logits, info
