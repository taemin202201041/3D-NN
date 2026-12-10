"""Draw nodes and edges on their fixed coordinates, coloured by the question type they serve (plan §5.2).

    python plot_modules.py                      every run with an activity file -> results/figures/<run_id>.png
    python plot_modules.py --only <substring>

One figure per run, 5 panels:
    [overview]   node colour = preferred type (grey = shared, white = silent), size = total task variance,
                 lines = strongest 3% |W| edges (seRNN only)
    [type t] x4  node colour intensity = share of type t (0..1), edges = top 5% of |W_ij| * mean|h_j| for type t
3D runs are drawn with a 3D axis (fixed view); 2D runs on the plane.
"""

from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = _ROOT  # sernn/
sys.path.insert(0, str(HERE))
from module_analysis import QT, node_level  # noqa: E402

TYPE_COLORS = ["#2a6fdb", "#e07b1a", "#2a9d55", "#c43c6b"]
TYPE_KO = ["서술형", "설명형", "예측형", "반사실형"]
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _ax(fig, pos, dim):
    if dim == 3:
        ax = fig.add_subplot(1, 5, pos, projection="3d")
        ax.view_init(elev=22, azim=-60)
    else:
        ax = fig.add_subplot(1, 5, pos)
        ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    if dim == 3:
        ax.set_zticks([])
    return ax


def _edges(ax, coords, score, q, dim, color, lw=0.6):
    off = ~np.eye(len(score), dtype=bool)
    thr = np.quantile(score[off], q)
    ii, jj = np.nonzero((score >= thr) & off & (score > 0))
    smax = score[ii, jj].max() if len(ii) else 1
    for i, j in zip(ii, jj):
        a = 0.15 + 0.6 * score[i, j] / smax
        pts = coords[[i, j]]
        if dim == 3:
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=a, lw=lw)
        else:
            ax.plot(pts[:, 0], pts[:, 1], color=color, alpha=a, lw=lw)


def _scatter(ax, coords, dim, **kw):
    if dim == 3:
        ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], depthshade=False, **kw)
    else:
        ax.scatter(coords[:, 0], coords[:, 1], **kw)


def draw(run: dict, results_dir: Path, out: Path):
    act = np.load(results_dir / "activity" / f"{run['run_id']}.npz")
    nl = node_level(act)
    coords = act["coords"].astype(float)
    dim = coords.shape[1]
    w = act["w_eff"] if "w_eff" in act.files else None
    fig = plt.figure(figsize=(22, 5.4))
    size = 15 + 160 * nl["tot"] / max(nl["tot"].max(), 1e-12)
    cols = [("white" if nl["silent"][i] else (TYPE_COLORS[nl["pref"][i]] if nl["spec"][i] else "#9a9a9a"))
            for i in range(len(coords))]
    ax = _ax(fig, 1, dim)
    if w is not None:
        _edges(ax, coords, np.abs(w), 0.97, dim, "#555555", 0.5)
    _scatter(ax, coords, dim, s=size, c=cols, edgecolors="black", linewidths=0.4)
    c = run["config"]
    ax.set_title(f"{c['name']} seed {c['seed']}\n선호 유형 (회색=공유, 흰색=무활동)", fontsize=9)
    for t in range(4):
        ax = _ax(fig, t + 2, dim)
        if w is not None:
            use = np.abs(w) * np.abs(act["mean_act"][t])[:, None]   # i -> j weighted by sender activity
            _edges(ax, coords, use, 0.95, dim, TYPE_COLORS[t], 0.6)
        rgba = matplotlib.colors.to_rgba_array([TYPE_COLORS[t]] * len(coords))
        rgba[:, 3] = 0.08 + 0.92 * np.clip((nl["share"][t] - 0.25) / 0.75, 0, 1)
        _scatter(ax, coords, dim, s=size, c=rgba, edgecolors="black", linewidths=0.3)
        ax.set_title(f"{TYPE_KO[t]} ({QT[t]})\n선호 노드 {int(((nl['pref'] == t) & nl['spec']).sum())}개", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    results_dir = Path(args.results)
    for line in (results_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") in ("ok", "nan") and r.get("files", {}).get("activity") and args.only in r["run_id"] and (results_dir / "activity" / f"{r['run_id']}.npz").exists():
            out = results_dir / "figures" / f"{r['run_id']}.png"
            draw(r, results_dir, out)
            print(out)


if __name__ == "__main__":
    main()
