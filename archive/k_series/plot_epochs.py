"""Per-epoch curves of finished runs -> results/figs/epochs_acc.png
Only what the training log keeps: train accuracy (all rows, training mode with input noise) and validation accuracy (all rows).
The 4-type mean was not logged per epoch; the dashed line marks the epoch chosen by the validation 4-type mean."""
import glob, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
NAMES = [("k3_compare_noprop__lstm", "LSTM"), ("k2_tetra4_noprop__position_mindist__", "위치 + 최소거리"), ("k4_roles_noprop__C_", "C 군집별 보조 과제"),
         ("k4_roles_noprop__B_gate_strong", "B 질문별 문 (강하게)"), ("k4_roles_noprop__D_", "D 군집 사이 3배 비용"), ("k4_roles_noprop__E2", "E2 역할 기준 스왑"),
         ("k3_compare_noprop__sernn_static_tetra", "정사면체 고정"), ("k4_roles_noprop__B_gate__", "B 질문별 문"), ("k2_tetra4_noprop__vswap__", "벡터 매칭 스왑"),
         ("k3_compare_noprop__sernn_static__", "일반 seRNN (격자, 고정)"), ("k4_roles_noprop__A_", "A 입출력 분리")]
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
TR, VA = "#2a78d6", "#eb6834"
fig, axes = plt.subplots(3, 4, figsize=(17, 10.5), sharex=True, sharey=True)
fig.patch.set_facecolor(BG)
for ax, (pre, nm) in zip(axes.flat, NAMES):
    r = json.load(open(sorted(glob.glob(str(HERE / "results/runs" / (pre + "*.json"))))[0], encoding="utf-8"))
    h, be = r["history"], r["metrics"]["best_epoch"]
    ep = range(1, len(h["accuracy"]) + 1)
    ax.set_facecolor(BG)
    ax.plot(ep, h["accuracy"], color=TR, lw=2, label="학습 (보기 단위, 학습 모드)")
    ax.plot(ep, h["val_accuracy"], color=VA, lw=2, label="검증 (보기 단위)")
    ax.axvline(be, color=MUTED, lw=1, ls="--")
    ax.text(be, 0.792, f" 선택 {be}", fontsize=8.5, color=MUTED, va="bottom", ha="left" if be < 95 else "right")
    ax.text(len(ep), h["accuracy"][-1], f"{h['accuracy'][-1]:.3f} ", fontsize=8.5, color=MUTED, ha="right", va="bottom")
    ax.text(len(ep), h["val_accuracy"][-1], f"{h['val_accuracy'][-1]:.3f} ", fontsize=8.5, color=MUTED, ha="right", va="top")
    ax.set_title(nm, fontsize=11, color=INK, loc="left")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
leg = axes.flat[-1]
leg.axis("off")
leg.legend(*axes.flat[0].get_legend_handles_labels(), loc="center left", frameon=False, fontsize=10.5)
leg.text(0.0, 0.18, "점선 = 검증 4유형 평균이 가장 높은 에포크\n(이 에포크의 가중치를 최종 모델로 씀)\n\n보기 단위 정확도라 4유형 평균(0.70-0.76)보다\n높게 나옴. 4유형 평균은 에포크마다\n기록하지 않았음.", fontsize=9.5, color=MUTED, va="top", transform=leg.transAxes)
axes[0, 0].set_ylim(0.79, 0.94)
for a in axes[-1]: a.set_xlabel("에포크", color=MUTED, fontsize=9.5)
fig.suptitle("에포크별 학습 / 검증 정확도 (PropNet 없음, 학습 0-9999 / 검증 10000-12499, 시드 38)", x=0.01, ha="left", fontsize=13, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(HERE / "results/figs/epochs_acc.png", dpi=140, facecolor=BG)
print("saved")
