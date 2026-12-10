"""12/09: theoretical inter-core communication if each model's 100 hidden nodes are split over K equal cores
(25 nodes each for K=4). Balanced partition by recursive Kernighan-Lin bisection on symmetrised |W| (the standard
SNN-to-neuromorphic mapping heuristic, e.g. SpiNeMap). Communication share = |W| crossing cores / total off-diagonal
|W| (each step every node sends its activity to every target it is connected to). Random split = (K-1)/K.
    python core_cut.py"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import glob, json
from pathlib import Path
import numpy as np, torch, networkx as nx
HERE = _ROOT  # sernn/
PATS = [("LSTM", "F1_E5_lstm"), ("일반 RNN", "F2_E5_rnn_g0"), ("seRNN 격자", "F3_E5_sernn_grid_d3"),
        ("정육면체 (정적)", "v2_27_e5_power__P3_E5_dist_pow3"), ("정사면체 + 좌표", "N1_tetra"), ("노드 하나씩", "N2_single"),
        ("정육면체 + 좌표", "N4_cube8"), ("스왑", "N3_vector"), ("최종", "V0_D2_P3_merge_cap45_act_train"), ("합치기만", "U6_merge_only")]
def W_of(rid):
    sd = torch.load(HERE/"results"/"weights"/f"{rid}.pt", map_location="cpu", weights_only=False); sd = sd.get("model", sd)
    if "core.lstm.weight_hh_l0" in sd: return sd["core.lstm.weight_hh_l0"].abs().reshape(4, 100, 100).sum(0).numpy()
    return np.abs(np.load(HERE/"results"/"activity"/f"{rid}.npz")["w_eff"])
def split(G, nodes, k, seed):
    if k == 1: return [nodes]
    a, b = nx.community.kernighan_lin_bisection(G.subgraph(nodes), weight="weight", seed=seed)
    return split(G, sorted(a), k//2, seed) + split(G, sorted(b), k//2, seed)
def cut(W, K):
    S = W + W.T; np.fill_diagonal(S, 0); G = nx.from_numpy_array(S); best = 1.0
    for seed in range(5):
        lab = np.zeros(len(W), int)
        for c, ns in enumerate(split(G, list(range(len(W))), K, seed)): lab[ns] = c
        off = ~np.eye(len(W), dtype=bool)
        best = min(best, float(W[off & (lab[:, None] != lab[None])].sum() / W[off].sum()))
    return best
out = {}
for name, pat in PATS:
    rs = []
    for f in sorted(glob.glob(str(HERE/"results"/"weights"/f"*{pat}*__s*.pt"))):
        rid = Path(f).stem
        if "lstm" not in rid and not (HERE/"results"/"activity"/f"{rid}.npz").exists(): continue
        W = W_of(rid); rs.append([cut(W, 2), cut(W, 4), cut(W, 8)])
    a = np.array(rs); out[name] = {"n": len(rs), "K2": a[:, 0].mean(), "K4": a[:, 1].mean(), "K8": a[:, 2].mean(), "K4_sd": a[:, 1].std()}
    print(f"{name:12s} n{len(rs)}  2코어 {a[:,0].mean()*100:4.0f}%  4코어 {a[:,1].mean()*100:4.0f}% (±{a[:,1].std()*100:.0f})  8코어 {a[:,2].mean()*100:4.0f}%")
print("무작위로 나누면: 2코어 50%  4코어 75%  8코어 88%")
json.dump(out, open(HERE/"logs"/"core_cut.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
