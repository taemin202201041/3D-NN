"""Silence one neuron at a time (kernel col, recurrent col, bias = 0 -> ReLU state 0) and measure the accuracy drop per question category (per option, test split).
Also silences whole clusters.  No training.  usage: python node_ablation.py <run prefix>  -> results/figs/ablate_<run_id>.json"""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
import run as RUN
from dataset import batches, load
from layout import Geometry
from model import SeRNN
from viz_nodes import CATS, category
HERE = Path(__file__).resolve().parent
r = json.load(open(sorted(glob.glob(str(HERE / "results/runs" / (sys.argv[1] + "*.json"))))[0], encoding="utf-8"))
cfg = r["config"]; dev = RUN.dev; data = load(cfg, HERE)
vt = torch.from_numpy(data["video"]).to(dev); full = data["splits"]["test"]; N0 = len(full["y"])
keep = np.sort(np.random.default_rng(0).choice(N0, min(N0, 24000), replace=False))
sp = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == N0 else v) for k, v in full.items()}
if data["meta"].get("attr_word_ids") is not None: cfg["model"]["attr_word_ids"] = data["meta"]["attr_word_ids"]
geom = Geometry(cfg, dev)
m = SeRNN(cfg, geom, data["video"].shape[2], sp["q"].shape[1], int(cfg["seed"]), emb=data["meta"].get("emb")).to(dev)
ck = torch.load(HERE / r["files"]["weights"], map_location=dev, weights_only=False); m.load_state_dict(ck["model"]); geom.set_coords(ck["coords"]); m.eval()
cat = np.array([category(t, s) for t, s in zip(sp["qtype"], sp["subtype"])])
B = list(batches(vt, sp, 1024, False, device=dev))
enc = []
def grab(mod, a): enc.append(a[0]); 
c = m.core
def correct():
    with torch.no_grad():
        return np.concatenate([(m(*x).argmax(-1) == y).cpu().numpy() for x, y in B])
def off(idx):
    s = [p.detach().clone() for p in (c.kernel, c.recurrent_kernel, c.bias)]
    with torch.no_grad(): c.kernel[:, idx] = 0; c.recurrent_kernel[:, idx] = 0; c.bias[idx] = 0
    ok = correct()
    with torch.no_grad():
        for p, q in zip((c.kernel, c.recurrent_kernel, c.bias), s): p.copy_(q)
    return ok
base = correct(); acc = lambda ok: np.array([ok[cat == k].mean() for k in range(8)])
drop, se = [], []
for i in range(c.units):
    d = base.astype(float) - off([i]).astype(float)
    drop.append([d[cat == k].mean() for k in range(8)]); se.append([d[cat == k].std() / np.sqrt((cat == k).sum()) for k in range(8)])
drop, se = np.array(drop), np.array(se)
lab = np.array(json.load(open(HERE / f"results/figs/nodes_{r['run_id']}.json", encoding="utf-8"))["clusters"])
cd = {int(k): (acc(base) - acc(off(np.where(lab == k)[0]))).tolist() for k in np.unique(lab)}
json.dump({"run_id": r["run_id"], "categories": CATS, "n": [int((cat == k).sum()) for k in range(8)], "base": acc(base).tolist(), "drop": drop.tolist(), "se": se.tolist(), "clusters": lab.tolist(), "cluster_drop": cd}, open(HERE / f"results/figs/ablate_{r['run_id']}.json", "w"))
print(r["run_id"], "n", [int((cat == k).sum()) for k in range(8)], "base", acc(base).round(3))
for k in range(8):
    o = np.argsort(-drop[:, k])[:5]
    print(CATS[k], [(int(i), f"C{lab[i]}", round(100 * drop[i, k], 1)) for i in o], "유의(>3se):", int((drop[:, k] > 3 * se[:, k]).sum()))
print("main:", np.bincount(drop.argmax(1)[(drop > 3 * se).any(1)], minlength=8), "inert", int((~(drop > 3 * se).any(1)).sum()))
for k, v in cd.items(): print("cluster", k, (lab == k).sum(), np.round(100 * np.array(v), 1))
