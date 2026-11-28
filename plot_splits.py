"""results/figs/splits_acc.json (eval_splits.py) -> results/figs/splits_acc.png : train / validation / test accuracy per model"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(HERE / "results/figs/splits_acc.json", encoding="utf-8"))
NAMES = {"k3_compare_noprop__lstm": "LSTM", "k3_compare_noprop__sernn_static__": "일반 seRNN (격자, 고정)",
         "k3_compare_noprop__sernn_static_tetra": "정사면체 고정", "k2_tetra4_noprop__position_mindist__": "위치 + 최소거리",
         "k2_tetra4_noprop__vswap__": "벡터 매칭 스왑", "k4_roles_noprop__A_": "A 입출력 분리", "k4_roles_noprop__B_gate__": "B 질문별 문",
         "k4_roles_noprop__B_gate_strong": "B 질문별 문 (강하게)", "k4_roles_noprop__C_": "C 군집별 보조 과제",
         "k4_roles_noprop__D_": "D 군집 사이 3배 비용", "k4_roles_noprop__E2": "E2 역할 기준 스왑",
         "k5b_cores_6k__sernn_static_avg3": "일반 seRNN + 3프레임 평균", "k5b_cores_6k__sernn_static__": "일반 seRNN (격자, 고정)",
         "k5b_cores_6k__lstm_avg3": "LSTM + 3프레임 평균", "k5b_cores_6k__lstm__": "LSTM",
         "k5b_cores_6k__E2_role_swap_avg3": "E2 역할 기준 스왑 + 3프레임 평균", "k5b_cores_6k__E2_role_swap__": "E2 역할 기준 스왑",
         "k5b_cores_6k__position_mindist_avg3": "위치 + 최소거리 + 3프레임 평균", "k5b_cores_6k__position_mindist__": "위치 + 최소거리"}
# usage: python plot_splits.py [k5]   k5 = 6000-video split (k5b runs, default), 15k = 15000-video split (k2-k4 runs)
SIX = (sys.argv[1] if len(sys.argv) > 1 else "k5") == "k5"
d = {r: v for r, v in d.items() if r.startswith("k5b") == SIX and any(r.startswith(k) for k in NAMES)}
name = lambda rid: next(v for k, v in NAMES.items() if rid.startswith(k))
runs = sorted(d, key=lambda r: d[r]["test"]["mean"])            # best at the top
RNG = ("0-3999", "4000-4999", "5000-5999") if SIX else ("0-9999", "10000-12499", "12500-14999")
SPL = [("train", f"학습 ({RNG[0]})", "#2a78d6", "o"), ("val", f"검증 ({RNG[1]})", "#eb6834", "s"), ("test", f"평가 ({RNG[2]})", "#1baf7a", "^")]
TYPES = ["서술", "설명", "예측", "반사실"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

fig, axes = plt.subplots(1, 5, figsize=(19, 6.4), sharey=True, gridspec_kw={"width_ratios": [1.6, 1, 1, 1, 1]})
fig.patch.set_facecolor("#fcfcfb")
y = range(len(runs))
for ai, ax in enumerate(axes):
    ax.set_facecolor("#fcfcfb")
    get = (lambda r, s: d[r][s]["mean"]) if ai == 0 else (lambda r, s, j=ai - 1: d[r][s]["types"][j])
    for i, r in enumerate(runs):
        vals = [get(r, s) for s, *_ in SPL]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=2, zorder=1)
    for s, lab, col, mk in SPL:
        ax.scatter([get(r, s) for r in runs], y, s=46, color=col, marker=mk, edgecolors="#fcfcfb", linewidths=1.5, zorder=3, label=lab)
    if ai == 0:
        for i, r in enumerate(runs):
            ax.text(d[r]["train"]["mean"] + 0.004, i, f"{d[r]['test']['mean']:.3f}", va="center", fontsize=8.5, color=MUTED)
    ax.set_title("4유형 평균 (주 지표)" if ai == 0 else TYPES[ai - 1], fontsize=11, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp_ in ("top", "right", "left"): ax.spines[sp_].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(colors=MUTED, labelsize=9, length=0)
axes[0].set_yticks(list(y)); axes[0].set_yticklabels([name(r) for r in runs], fontsize=10, color=INK)
allm = [d[r][s]["mean"] for r in runs for s in ("train", "val", "test")]
axes[0].set_xlim(min(allm) - 0.01, max(allm) + 0.03)
axes[0].text(0.69, -1.15, "숫자 = 평가 정확도", fontsize=8.5, color=MUTED)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 1.0))
fig.suptitle("학습 / 검증 / 평가 정확도 (PropNet 없음, 시드 38, 가장 좋은 검증 에포크의 가중치)", x=0.01, ha="left", fontsize=13, color=INK)
fig.text(0.01, 0.005, "서술 = 문항별 정확도, 설명·예측·반사실 = 문제 단위(보기를 모두 맞혀야 정답). 위에서부터 평가 4유형 평균이 높은 순.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(HERE / ("results/figs/splits_acc_6k.png" if SIX else "results/figs/splits_acc.png"), dpi=150, facecolor=fig.get_facecolor())
print("saved")
