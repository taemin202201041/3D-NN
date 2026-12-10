"""12/03: per-cluster x per-task effect of one run (cluster switch-off drop and activity share) as heatmaps.

    python plot_cluster_task.py --json logs/cluster_final_T.json --name T1_dist_squared --out figures/T1_군집별_과제영향.png
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

KO = ["개수", "존재", "색", "모양", "재질", "설명", "예측", "반사실"]
BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
INK, INK2 = "#191919", "#666666"


def panel(ax, M, title, rows, cols, fmt, vmax, note):
    ax.imshow(np.clip(M, 0, None), cmap=BLUE, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            dark = max(v, 0) / vmax > 0.55
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=9, color="#ffffff" if dark else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=9, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=9, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="#ffffff", linewidth=2); ax.tick_params(which="minor", length=0)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
    ax.text(0, -0.13, note, transform=ax.transAxes, fontsize=8, color=INK2, va="top", wrap=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.rcParams["font.family"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
    r = [x for x in json.loads(Path(a.json).read_text(encoding="utf-8")) if x["name"] == a.name][0]
    cl = r["clusters"]
    drop = np.array([c["drop"] for c in cl]); share = np.array([c["act_share"] for c in cl])
    rows = [f"C{c['cluster']} ({c['size']}개, 꺼진 {c['dead_in_cluster']})" for c in cl]
    cols = [f"{k}\n{b:.2f}" for k, b in zip(KO, r["base"])]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor="#ffffff")
    panel(axes[0], drop, "① 군집을 껐을 때 정확도 하락 (클수록 그 과제에 중요)", rows, cols,
          lambda v: f"{0.0 if abs(v) < 0.005 else v:.2f}", max(0.3, drop.max()),
          "열 이름 아래 숫자 = 끄기 전 정확도. 음수(끈 뒤 오히려 오름)는 흰색으로 둠.")
    panel(axes[1], share, "② 과제별 활동 비중 (그 과제를 풀 때 쓰인 활동 중 이 군집 몫)", rows, KO,
          lambda v: f"{v:.2f}", max(0.3, share.max()),
          "열마다 8개 군집의 합 = 1. 1/8 = 0.125보다 크면 평균보다 많이 쓰임.")
    fig.suptitle(f"{a.name} — 군집별 × 과제별 영향  (검증 {r['n_val']:,}개, seed 38, 군집 8개 = 8곳 배치)",
                 fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print("saved", a.out)


if __name__ == "__main__":
    main()
