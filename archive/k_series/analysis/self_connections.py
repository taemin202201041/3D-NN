"""Self-connections (diagonal of the recurrent matrix): share of |W|, mean size vs off-diagonal, and test accuracy per question group
(per option, 24000 test samples) with the diagonal set to 0.  usage (repo root): python -X utf8 analysis/self_connections.py <run prefix> ..."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import run as RUN
from dataset import batches, load
from layout import Geometry
from model import SeRNN
from viz_nodes import category
G = np.array([0,0,1,1,1,2,3,3])
cache = {}
for p in sys.argv[1:]:
    r = json.load(open(sorted(glob.glob(f"results/runs/{p}*.json"))[0], encoding="utf-8")); cfg = r["config"]; dev = RUN.dev
    key = json.dumps(cfg["data"], sort_keys=True)
    if key not in cache:
        data = load(cfg, Path(".")); full = data["splits"]["test"]; N0 = len(full["y"])
        keep = np.sort(np.random.default_rng(0).choice(N0, min(N0, 24000), replace=False))
        sp = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == N0 else v) for k, v in full.items()}
        cache[key] = (data, sp, torch.from_numpy(data["video"]).to(dev))
    data, sp, vt = cache[key]
    if data["meta"].get("attr_word_ids") is not None: cfg["model"]["attr_word_ids"] = data["meta"]["attr_word_ids"]
    geom = Geometry(cfg, dev)
    m = SeRNN(cfg, geom, data["video"].shape[2], sp["q"].shape[1], int(cfg["seed"]), emb=data["meta"].get("emb")).to(dev)
    ck = torch.load(r["files"]["weights"], map_location=dev, weights_only=False); m.load_state_dict(ck["model"]); geom.set_coords(ck["coords"]); m.eval()
    cat = np.array([category(t, s) for t, s in zip(sp["qtype"], sp["subtype"])]); grp = G[cat]
    B = list(batches(vt, sp, 1024, False, device=dev)); c = m.core
    def ok():
        with torch.no_grad(): return np.concatenate([(m(*x).argmax(-1) == y).cpu().numpy() for x, y in B])
    W = c.effective_recurrent().detach().abs()
    dg = torch.diagonal(W); offm = W.sum() - dg.sum()
    pos = (torch.diagonal(c.recurrent_kernel.detach() * c.rec_mask) > 0).float().mean().item()
    b = ok()
    s = c.recurrent_kernel.detach().clone()
    with torch.no_grad(): c.recurrent_kernel.fill_diagonal_(0)
    a = ok()
    with torch.no_grad(): c.recurrent_kernel.copy_(s)
    f = lambda o: [round(o[grp == j].mean() * 100, 1) for j in range(4)]
    print(f"{p:36s} |self| share={dg.sum().item()/W.sum().item():.3f} (1/100 if uniform) self mean={dg.mean().item():.3f} vs other={offm.item()/9900:.4f} positive={pos:.2f}")
    print(f"   base {f(b)}  no-self {f(a)}  drop {[round(x-y,1) for x,y in zip(f(b),f(a))]}")
