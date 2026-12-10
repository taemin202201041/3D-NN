"""12/10 deck: run the recurrent core of a trained model on 4 real CPU processes ("cores", 25 hidden nodes each) and
measure what has to travel between them.
Each process owns 25 nodes and their incoming weights. Every time step it sends the current state of its nodes to the
other processes - but only the nodes that still have a kept connection into that process (same keep rule as
comm_budget.py: all within-core links + the strongest `budget` share of the between-core links). Measured per run:
  - values sent between processes per step (dense) and how many of them are non-zero (event-driven / spike-like count)
  - bytes actually pushed through the pipes, wall-clock time of the T-step loop (median of 3)
  - check: final hidden state equals the single-process masked model (max abs diff) and subset accuracy.
Inputs to the core (x @ K + b, or the LSTM input projection) are computed once centrally and handed to each process,
so only the recurrent traffic is measured. CPU only.
    python core_sim.py [--n 4096] [--budgets 1,0.1,0.05] -> logs/core_sim.json"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse, json, time, statistics, threading
import multiprocessing as mp
from pathlib import Path
import numpy as np, torch, networkx as nx

PATS = [("합치기만", "U6_merge_only"), ("LSTM", "F1_E5_lstm"), ("일반 RNN", "F2_E5_rnn_g0"), ("최종", "V0_D2_P3_merge_cap45_act_train"),
        ("노드 하나씩", "N2_single"), ("정육면체 γ 0.1", "G01_P3_gamma0_1"),
        ("정육면체 γ 0.03", "v2_27_e5_power__P3_E5_dist_pow3"), ("정육면체 γ 0.01", "G001_P3_gamma0_01")]
K = 4


def split(G, nodes, k, seed):
    if k == 1: return [nodes]
    a, b = nx.community.kernighan_lin_bisection(G.subgraph(nodes), weight="weight", seed=seed)
    return split(G, sorted(a), k // 2, seed) + split(G, sorted(b), k // 2, seed)


def partition(W):
    S = W + W.T; np.fill_diagonal(S, 0); G = nx.from_numpy_array(S); off = ~np.eye(len(W), dtype=bool); best = None
    for seed in range(5):
        lab = np.zeros(len(W), int)
        for c, ns in enumerate(split(G, list(range(len(W))), K, seed)): lab[ns] = c
        cut = W[off & (lab[:, None] != lab[None])].sum() / W[off].sum()
        if best is None or cut < best[0]: best = (cut, lab)
    return best[1]


# ------------------------------------------------------------------ worker (one "core")
def worker(c, spec, conns, q_out, barrier):
    """spec: dict with own nodes, local weights, inputs; conns[d] = (send_conn, recv_conn) to/from core d."""
    torch.set_num_threads(1)
    own, kind, T = spec["own"], spec["kind"], spec["T"]
    U = spec["U"]                                     # [B, T, 25] seRNN  or [B, T, 4*25] LSTM (input projection)
    B = U.shape[0]
    send_idx = spec["send_idx"]                       # d -> local positions of own nodes core d needs
    recv_idx = spec["recv_idx"]                       # d -> global ids received from core d
    Wloc = spec["W"]                                  # seRNN: [100, 25] incoming (rows = source global id); LSTM: [100, 100] (rows source, cols 4 gates x 25)
    times = []
    for rep in range(3):
        h_full = np.zeros((B, 100), np.float32)       # this core's view of the global state (only filled where known)
        h = np.zeros((B, len(own)), np.float32); cst = np.zeros((B, len(own)), np.float32)
        sent_vals = sent_nz = sent_bytes = 0
        barrier.wait(); t0 = time.perf_counter()
        for t in range(T):
            h_full[:, own] = h
            senders = []
            for d, idx in send_idx.items():           # send own states other cores need (threads: big messages would deadlock)
                if len(idx):
                    msg = np.ascontiguousarray(h[:, idx])
                    th = threading.Thread(target=conns[d][0].send_bytes, args=(msg.tobytes(),)); th.start(); senders.append(th)
                    sent_vals += msg.size; sent_nz += int(np.count_nonzero(msg)); sent_bytes += msg.nbytes
            for d, gids in recv_idx.items():
                if len(gids):
                    buf = conns[d][1].recv_bytes(); h_full[:, gids] = np.frombuffer(buf, np.float32).reshape(B, len(gids))
            for th in senders: th.join()
            if kind == "sernn":
                new = np.maximum(U[:, t] + h_full @ Wloc, 0)
                h = ((1 - spec["lk"]) * h + spec["lk"] * new) * spec["nm"]
            else:
                g = U[:, t] + h_full @ Wloc                # [B, 100] = 4 gates x 25 own units
                n = len(own); i_, f_, g_, o_ = g[:, :n], g[:, n:2 * n], g[:, 2 * n:3 * n], g[:, 3 * n:]
                sig = lambda z: 1 / (1 + np.exp(-z))
                cst = sig(f_) * cst + sig(i_) * np.tanh(g_); h = sig(o_) * np.tanh(cst)
        times.append(time.perf_counter() - t0)
    q_out.put((c, h, sent_vals, sent_nz, sent_bytes, times))


def run_distributed(kind, lab, Wm, U_all, T, lk=None, nm=None):
    """Wm: masked recurrent weights, rows = source, cols = target ([100,100] seRNN; LSTM [100, 400] gate-major)."""
    cores = [np.where(lab == c)[0] for c in range(K)]
    pipes = {(a, b): mp.Pipe(duplex=False) for a in range(K) for b in range(K) if a != b}   # (recv_end, send_end) a->b
    specs = []
    for c, own in enumerate(cores):
        if kind == "sernn":
            Wloc = Wm[:, own].astype(np.float32); U = U_all[:, :, own]
            need = lambda src, dst: np.abs(Wm[np.ix_(src, dst)]).sum(1) > 0
        else:
            cols = np.concatenate([own + 100 * g for g in range(4)])
            Wloc = Wm[:, cols].astype(np.float32); U = U_all[:, :, cols]
            need = None
        specs.append(dict(own=own, kind=kind, T=T, U=np.ascontiguousarray(U), W=Wloc, lk=lk,
                          nm=None if nm is None else nm[own]))
    def needs(src, dst):
        if kind == "sernn": return np.abs(Wm[np.ix_(src, dst)]).sum(1) > 0
        cols = np.concatenate([dst + 100 * g for g in range(4)]); return np.abs(Wm[np.ix_(src, cols)]).sum(1) > 0
    for c, own in enumerate(cores):
        specs[c]["send_idx"] = {d: np.where(needs(own, cores[d]))[0] for d in range(K) if d != c}
        specs[c]["recv_idx"] = {d: cores[d][needs(cores[d], own)] for d in range(K) if d != c}
    q = mp.Queue(); barrier = mp.Barrier(K); procs = []
    for c in range(K):
        conns = {d: (pipes[(c, d)][1], pipes[(d, c)][0]) for d in range(K) if d != c}
        p_ = mp.Process(target=worker, args=(c, specs[c], conns, q, barrier)); p_.start(); procs.append(p_)
    res = [q.get() for _ in range(K)]
    for p_ in procs: p_.join()
    h = np.zeros((U_all.shape[0], 100), np.float32); sv = snz = sb = 0; tm = []
    for c, hc, a, b, by, times in res:
        h[:, cores[c]] = hc; sv += a; snz += b; sb += by; tm.append(times)
    wall = statistics.median([max(t[r] for t in tm) for r in range(3)])
    return h, sv / T, snz / T, sb, wall


if __name__ == "__main__":
    from model import Model
    from train import Data, ledger, resolve, scores
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--budgets", default="1,0.1,0.05"); ap.add_argument("--seeds", default="38,42")
    ap.add_argument("--out", default="logs/core_sim.json")
    a = ap.parse_args(); budgets = [float(x) for x in a.budgets.split(",")]
    torch.set_num_threads(8)
    res = resolve("results"); dev = torch.device("cpu")
    runs = [r for r in ledger(res) if r.get("status") == "ok" and r.get("files", {}).get("weights")]
    out = json.load(open(a.out, encoding="utf-8")) if Path(a.out).exists() else {}
    data = None
    for name, pat in PATS:
        cand = []
        for sd_ in [int(x) for x in a.seeds.split(",")]:
            cand = [r for r in runs if pat in r["run_id"] and int(r["config"]["seed"]) == sd_ and (res / r["files"]["weights"]).exists()]
            if cand: break
        if not cand: print("skip", name); continue
        r = cand[0]; cfg = r["config"]
        if data is None: data = Data(cfg, dev); tei = data.idx["test"][: a.n]
        model = Model(cfg, data.meta, int(cfg["seed"]))
        sd = torch.load(res / r["files"]["weights"], map_location=dev, weights_only=False)
        for k_, v_ in model.state_dict().items(): sd.setdefault(k_, v_)
        model.load_state_dict(sd); model.eval(); core = model.core
        lstm = hasattr(core, "lstm")
        # capture core inputs and the readout mask for the subset
        cap = {"x": [], "ag": []}
        hk = core.register_forward_hook(lambda m, i, o: cap["x"].append(i[0].detach()))
        hk2 = model.register_forward_pre_hook(lambda m, i: cap["ag"].append(i[3].detach()))
        with torch.no_grad():
            for i in range(0, len(tei), 1024):
                sl, qq, qt, ag, _, pre = data.batch(tei[i:i + 1024]); model(sl, qq, qt, ag, pre)
        hk.remove(); hk2.remove()
        x = torch.cat(cap["x"]); agr = torch.cat(cap["ag"]); T = x.shape[1]
        with torch.no_grad():
            if lstm:
                L = core.lstm; Wih, Whh0 = L.weight_ih_l0, L.weight_hh_l0.clone()
                U_all = (x @ Wih.T + L.bias_ih_l0 + L.bias_hh_l0).numpy()       # [B, T, 400]  gate-major (i, f, g, o)
                W = Whh0.abs().reshape(4, 100, 100).sum(0).numpy()            # [target, source]
            else:
                U_all = (x @ (core.K * core.Min) + core.b).numpy()
                Wfull = core.w_eff().detach().numpy()                          # h @ W: rows source, cols target
                W = np.abs(Wfull).T                                             # [target, source] like comm_budget
                lk = float(torch.sigmoid(core.leak_logit)) if hasattr(core, "leak_logit") else float(core.leak)
                nm = (core.node_mask * core.gain).numpy()
        del x
        lab = partition(W); off = ~np.eye(100, dtype=bool); cross = off & (lab[:, None] != lab[None])
        cv = np.sort(W[cross])[::-1]
        rec = {"name": name, "seed": int(cfg["seed"]), "run_id": r["run_id"], "n": len(tei), "T": T, "runs": {}}
        for b in budgets:
            nkeep = int(round(b * len(cv))); thr = cv[nkeep - 1] if nkeep > 0 else np.inf
            keep = ~cross | (W >= thr)                                         # [target, source]
            if lstm:
                Wm = (Whh0.numpy() * np.tile(keep, (4, 1))).T                  # [source, 400]
                h, sv, snz, sb, wall = run_distributed("lstm", lab, Wm, U_all, T)
                with torch.no_grad():                                          # single-process reference
                    hh = torch.zeros(len(tei), 100); cc = torch.zeros(len(tei), 100); Ut = torch.tensor(U_all); Wt = torch.tensor(Wm)
                    for t in range(T):
                        g = Ut[:, t] + hh @ Wt; i_, f_, g_, o_ = g.chunk(4, -1)
                        cc = torch.sigmoid(f_) * cc + torch.sigmoid(i_) * torch.tanh(g_); hh = torch.sigmoid(o_) * torch.tanh(cc)
                hout = torch.tensor(h)
            else:
                Wm = Wfull * keep.T                                            # rows source, cols target
                h, sv, snz, sb, wall = run_distributed("sernn", lab, Wm, U_all, T, lk, nm)
                with torch.no_grad():
                    hh = torch.zeros(len(tei), 100); Ut = torch.tensor(U_all); Wt = torch.tensor(Wm, dtype=torch.float32); nmt = torch.tensor(nm)
                    for t in range(T):
                        hh = ((1 - lk) * hh + lk * torch.relu(Ut[:, t] + hh @ Wt)) * nmt
                hout = torch.tensor(h) * core.out_mask
                hh = hh * core.out_mask
            diff = float((hout - hh).abs().max())
            with torch.no_grad():
                pred = (model.readout(hout) + (model.allowed[agr] - 1) * 1e9).argmax(-1).numpy()
            acc = scores(pred, data.s, tei)["mean4"]
            rec["runs"][str(b)] = dict(vals_per_step=sv, nonzero_per_step=snz, bytes=sb, wall_s=wall, max_diff=diff, acc_subset=acc,
                                       links_kept=int((keep & cross).sum()), links_cross=int(cross.sum()))
            print(f"{name:14s} b={b:<5} sent/step {sv:9.0f} nonzero {snz:9.0f} MB {sb/1e6:8.1f} wall {wall:6.2f}s diff {diff:.1e} acc {acc*100:.1f}", flush=True)
        out[name] = rec; json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
