"""Neuron clustering helpers for the 'cluster' layout methods (opt-in): find communities in |W| and pack each community into a compact block of grid slots.

communities(a)       Newman spectral modularity (same algorithm as metrics._modularity) -> labels, Q
layout_from_labels   mode "pack": communities fill consecutive grid slots (axis 0 slowest = slabs), neighbouring communities next to each other
                     mode "spectral": 3 low eigenvectors of the normalised graph Laplacian -> optimal one-to-one assignment to the grid slots
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def communities(a: np.ndarray):
    k = a.sum(1)
    two_m = k.sum()
    if two_m == 0:
        return np.zeros(len(a), int), 0.0
    b = a - np.outer(k, k) / two_m
    groups, final = [np.arange(len(a))], []
    while groups:
        g = groups.pop()
        bg = b[np.ix_(g, g)].copy()
        bg -= np.diag(bg.sum(1))
        vals, vecs = np.linalg.eigh(bg)
        s = np.where(vecs[:, -1] >= 0, 1.0, -1.0)
        if vals[-1] <= 1e-8 or s @ bg @ s <= 1e-8 or abs(s.sum()) == len(s):
            final.append(g)
            continue
        groups += [g[s > 0], g[s < 0]]
    labels = np.empty(len(a), int)
    for i, g in enumerate(final):
        labels[g] = i
    return labels, float((b * (labels[:, None] == labels[None, :])).sum() / two_m)


def _fiedler(a: np.ndarray) -> np.ndarray:
    """second eigenvector of the graph Laplacian (ordering inside a community / between communities)"""
    if len(a) < 3:
        return np.arange(len(a), dtype=float)
    lap = np.diag(a.sum(1)) - a
    vals, vecs = np.linalg.eigh(lap)
    return vecs[:, 1]


def layout_from_labels(labels: np.ndarray, a: np.ndarray, slots: np.ndarray, mode: str = "pack") -> np.ndarray:
    """new coordinates [n, dim]: neuron i sits on one of the grid `slots`; every slot is used once"""
    n, dim = len(labels), slots.shape[1]
    if mode == "spectral":
        deg = np.maximum(a.sum(1), 1e-9)
        lsym = np.eye(n) - a / np.sqrt(np.outer(deg, deg))
        vals, vecs = np.linalg.eigh(lsym)
        emb = vecs[:, 1:1 + dim]
        lo, hi = emb.min(0), emb.max(0)
        emb = (emb - lo) / np.maximum(hi - lo, 1e-9) * (slots.max(0) - slots.min(0)) + slots.min(0)
        cost = ((emb[:, None, :] - slots[None, :, :]) ** 2).sum(-1)
        r, c = linear_sum_assignment(cost)
        out = np.empty((n, dim), np.float32)
        out[r] = slots[c]
        return out
    ks = np.unique(labels)
    if len(ks) > 1:
        q = np.array([[a[np.ix_(labels == k, labels == l)].sum() for l in ks] for k in ks])
        np.fill_diagonal(q, 0.0)
        corder = ks[np.argsort(_fiedler(q))]                        # strongly connected communities end up next to each other
    else:
        corder = ks
    neuron_order = []
    for k in corder:
        idx = np.flatnonzero(labels == k)
        neuron_order += idx[np.argsort(_fiedler(a[np.ix_(idx, idx)]))].tolist()
    slot_order = np.lexsort(tuple(slots[:, d] for d in reversed(range(dim))))        # axis 0 slowest: consecutive slots form slabs
    out = np.empty((n, dim), np.float32)
    out[np.asarray(neuron_order)] = slots[slot_order]
    return out
