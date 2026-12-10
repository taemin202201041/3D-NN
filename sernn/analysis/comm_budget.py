"""12/09 deck: 'split the hidden layer over 4 cores and limit the traffic between cores' (evaluation only).
For each trained run: partition the 100 hidden nodes into 4 equal cores (recursive Kernighan-Lin on symmetrised |W|,
best of 5 seeds - same as core_cut.py), keep every within-core connection and only the strongest `budget` share
(by |W|) of the between-core connections, zero the rest, and score the test split.
budget 1.0 = original model, 0.0 = cores never talk to each other.
    python comm_budget.py [--budgets 1,0.5,0.2,0.1,0.05,0]   -> logs/comm_budget.json"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse, json
from pathlib import Path
import numpy as np, torch, networkx as nx
from model import Model
from train import Data, ledger, predict, resolve, scores
PATS = [("LSTM", "F1_E5_lstm"), ("일반 RNN", "F2_E5_rnn_g0"), ("seRNN 격자", "F3_E5_sernn_grid_d3"),
        ("정육면체 (정적)", "v2_27_e5_power__P3_E5_dist_pow3"), ("정사면체 + 좌표", "N1_tetra"), ("노드 하나씩", "N2_single"),
        ("정육면체 + 좌표", "N4_cube8"), ("스왑", "N3_vector"), ("최종", "V0_D2_P3_merge_cap45_act_train"), ("합치기만", "U6_merge_only"),
        ("정육면체 γ 0.01", "G001_P3_gamma0_01"), ("정육면체 γ 0.1", "G01_P3_gamma0_1")]
def split(G, nodes, k, seed):
    if k == 1: return [nodes]
    a, b = nx.community.kernighan_lin_bisection(G.subgraph(nodes), weight="weight", seed=seed)
    return split(G, sorted(a), k // 2, seed) + split(G, sorted(b), k // 2, seed)
def partition(W, K=4):
    S = W + W.T; np.fill_diagonal(S, 0); G = nx.from_numpy_array(S); off = ~np.eye(len(W), dtype=bool); best = None
    for seed in range(5):
        lab = np.zeros(len(W), int)
        for c, ns in enumerate(split(G, list(range(len(W))), K, seed)): lab[ns] = c
        cut = W[off & (lab[:, None] != lab[None])].sum() / W[off].sum()
        if best is None or cut < best[0]: best = (cut, lab)
    return best[1]
ap = argparse.ArgumentParser(); ap.add_argument("--budgets", default="1,0.5,0.2,0.1,0.05,0"); ap.add_argument("--out", default="logs/comm_budget.json")
a = ap.parse_args(); budgets = [float(x) for x in a.budgets.split(",")]
res = resolve("results"); dev = torch.device("cpu")  # CPU: GPU is busy with training lanes
runs = [r for r in ledger(res) if r.get("status") == "ok" and r.get("files", {}).get("weights")]
out = json.load(open(a.out, encoding="utf-8")) if Path(a.out).exists() else {}
data = None
for name, pat in PATS:
    for r in runs:
        rid = r["run_id"]
        if pat not in rid or rid in out or not (res / r["files"]["weights"]).exists(): continue
        cfg = r["config"]
        if data is None: data = Data(cfg, dev); tei = data.idx["test"]
        model = Model(cfg, data.meta, int(cfg["seed"])).to(dev)
        sd = torch.load(res / r["files"]["weights"], map_location=dev, weights_only=False)
        for k_, v_ in model.state_dict().items(): sd.setdefault(k_, v_)
        model.load_state_dict(sd); model.eval()
        lstm = hasattr(model.core, "lstm")
        if lstm:
            Whh0 = model.core.lstm.weight_hh_l0.data.clone(); W = Whh0.abs().reshape(4, 100, 100).sum(0).cpu().numpy()
        else:
            M0 = model.core.M.clone(); W = model.core.w_eff().detach().abs().cpu().numpy()
        lab = partition(W); off = ~np.eye(100, dtype=bool); cross = off & (lab[:, None] != lab[None])
        cv = np.sort(W[cross])[::-1]; rec = {"name": name, "seed": cfg["seed"], "cut": float(W[cross].sum() / W[off].sum()), "acc": {}}
        for b in budgets:
            n = int(round(b * len(cv))); thr = cv[n - 1] if n > 0 else np.inf
            keep = ~cross | (W >= thr)                                   # [target i, source j]
            kt = torch.tensor(keep, dtype=torch.float32, device=dev)
            with torch.no_grad():
                if lstm: model.core.lstm.weight_hh_l0.data = Whh0 * kt.repeat(4, 1)
                else: model.core.M.copy_(M0 * kt)
            sc = scores(predict(model, data, tei), data.s, tei); rec["acc"][str(b)] = sc["mean4"]
        out[rid] = rec; json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{name:12s} s{cfg['seed']} cut {rec['cut']:.2f} " + " ".join(f"{b}:{v*100:.1f}" for b, v in rec["acc"].items()), flush=True)
