"""What does each cluster do?  (no training; finished run, test split)

1. probing: from the hidden state of ONE cluster at observed step t, can a linear classifier read scene information at t?
   targets per (video, t): number of objects, each colour / shape / material present, an object moving fast, two objects close
   (contact proxy), an object entering.  Cluster-size control: random 12-node subsets of the cluster (5 draws, mean);
   train/test split by video.  Score = balanced accuracy (0.5 = chance; count: plain accuracy, chance ~ majority).
2. time profile: mean activity of each cluster at each of the 38 steps, per question category (all test samples).
3. what goes wrong when a cluster is silenced: count questions -> mean (predicted - true count); multiple choice -> change in
   the rate of answering 'correct'; plus per-category accuracy drop.
usage: python cluster_roles.py <run prefix>   -> results/figs/roles_<run_id>.json"""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
import run as RUN
from dataset import batches, load
from layout import Geometry
from model import SeRNN
from questions import CLASSES
from viz_nodes import CATS, category

HERE = Path(__file__).resolve().parent
r = json.load(open(sorted(glob.glob(str(HERE / "results/runs" / (sys.argv[1] + "*.json"))))[0], encoding="utf-8"))
cfg = r["config"]; dev = RUN.dev; data = load(cfg, HERE)
vt = torch.from_numpy(data["video"]).to(dev); sp = data["splits"]["test"]
if data["meta"].get("attr_word_ids") is not None: cfg["model"]["attr_word_ids"] = data["meta"]["attr_word_ids"]
geom = Geometry(cfg, dev)
m = SeRNN(cfg, geom, data["video"].shape[2], sp["q"].shape[1], int(cfg["seed"]), emb=data["meta"].get("emb")).to(dev)
ck = torch.load(HERE / r["files"]["weights"], map_location=dev, weights_only=False); m.load_state_dict(ck["model"]); geom.set_coords(ck["coords"]); m.eval()
c = m.core; c.keep_seq = True
lab = np.array(json.load(open(HERE / f"results/figs/nodes_{r['run_id']}.json", encoding="utf-8"))["clusters"]); K = int(lab.max()) + 1
cat = np.array([category(t, s) for t, s in zip(sp["qtype"], sp["subtype"])])
FA = max(1, int(cfg["model"].get("frame_avg", 0)))         # model.frame_avg: the observed part is FA-1 steps shorter (moving average)
TOBS, F = 26 - (FA - 1), 26
NT = TOBS + 12                                               # all core steps
VOFF = (FA - 1) // 2                                         # scene targets of averaged step i = the middle frame of its window

# ---- 2. time profile + collect states of one descriptive question per video for probing
first = {}
for i in np.where(sp["qtype"] == 0)[0]:
    first.setdefault(int(sp["scene"][i]), i)
pidx = np.array(sorted(first.values()))
prof = np.zeros((8, NT, c.units)); cnt = np.zeros(8)
has_gate = hasattr(m, "gate_head"); gsum = np.zeros((8, 4))
with torch.no_grad():
    for x, y in batches(vt, sp, 1024, False, device=dev):
        pass
    B = 1024
    for s in range(0, len(sp["y"]), B):
        sl = slice(s, s + B)
        sub = {k: (v[sl] if isinstance(v, np.ndarray) and len(v) == len(sp["y"]) else v) for k, v in sp.items()}
        for x, y in batches(vt, sub, B, False, device=dev):
            m(*x); h = c.seq.float().cpu().numpy()
            gt = m._gate.cpu().numpy() if has_gate else None
        cc = cat[sl]
        if has_gate:
            for k in range(8):
                if (cc == k).any(): gsum[k] += gt[cc == k].sum(0)
        for k in range(8):
            if (cc == k).any(): prof[k] += h[cc == k].sum(0); cnt[k] += (cc == k).sum()
    prof /= np.maximum(cnt, 1)[:, None, None]
    sub = {k: (v[pidx] if isinstance(v, np.ndarray) and len(v) == len(sp["y"]) else v) for k, v in sp.items()}
    H, V = [], []
    for x, y in batches(vt, sub, 512, False, device=dev):
        m(*x); H.append(c.seq[:, :TOBS].float().cpu().numpy()); V.append(x[0][:, VOFF:VOFF + TOBS, :6 * F].cpu().numpy())
H = np.concatenate(H); V = np.concatenate(V).reshape(len(pidx), TOBS, 6, F)
time_prof = {int(k): [[float(prof[j, t, lab == k].mean()) for t in range(NT)] for j in range(8)] for k in range(K)}

# ---- 1. probing targets
pres = V[..., 4] > 0.5
npres = pres.sum(-1)
speed = np.hypot(V[..., 2], V[..., 3]); speed[~pres] = 0
xy = V[..., :2]
d = np.linalg.norm(xy[:, :, :, None] - xy[:, :, None], axis=-1)
both = pres[:, :, :, None] & pres[:, :, None]
d[~both] = np.inf; d[:, :, np.arange(6), np.arange(6)] = np.inf
mind = d.min((-1, -2))
from perception import COLORS, MATERIALS, SHAPES
T = {"물체 수": np.minimum(npres, 6)}
for j, nm in enumerate(COLORS): T[f"색:{nm}"] = (V[..., 13 + j] > 0.5).any(-1)
for j, nm in enumerate(MATERIALS): T[f"재질:{nm}"] = (V[..., 21 + j] > 0.5).any(-1)
for j, nm in enumerate(SHAPES): T[f"모양:{nm}"] = (V[..., 23 + j] > 0.5).any(-1)
fast = speed.max(-1); T["빠르게 움직임"] = fast > np.quantile(fast[npres > 0], 0.5)
fin = np.isfinite(mind); thr = np.quantile(mind[fin], 0.15); T["두 물체 근접(충돌 근사)"] = fin & (mind < thr)
ent = np.zeros_like(npres, bool); ent[:, 1:] = npres[:, 1:] > npres[:, :-1]; T["물체 등장"] = ent
GROUP = {"물체 수": "개수", "빠르게 움직임": "움직임", "두 물체 근접(충돌 근사)": "충돌", "물체 등장": "등장"}
rng = np.random.default_rng(0)
vid = np.arange(len(pidx)); rng.shuffle(vid); tr_v = np.zeros(len(pidx), bool); tr_v[vid[: len(vid) // 2]] = True
trm = np.repeat(tr_v[:, None], TOBS, 1).ravel()
Hf = H.reshape(-1, c.units)


def bal(yt, yp):
    cl = np.unique(yt)
    return float(np.mean([(yp[yt == k] == k).mean() for k in cl]))


def probe(cols, y):
    y = y.ravel()
    if len(np.unique(y[trm])) < 2: return None
    X = Hf[:, cols]
    mu, sd = X[trm].mean(0), X[trm].std(0) + 1e-6
    X = (X - mu) / sd
    sub_tr = np.where(trm)[0]; sub_tr = rng.choice(sub_tr, min(len(sub_tr), 20000), replace=False)
    clf = LogisticRegression(max_iter=300, class_weight="balanced").fit(X[sub_tr], y[sub_tr])
    return bal(y[~trm], clf.predict(X[~trm]))


SIZE = 12
groups = {f"C{k}": np.where(lab == k)[0] for k in range(K)}
groups["전체 100"] = np.arange(c.units)
probe_res = {}
for g, idx in groups.items():
    if len(idx) == 0: continue
    row = {}
    for tn, y in T.items():
        if g.startswith("C") and len(idx) > SIZE:
            vals = [probe(rng.choice(idx, SIZE, replace=False), y) for _ in range(5)]
            vals = [v for v in vals if v is not None]; row[tn] = float(np.mean(vals)) if vals else None
        else:
            row[tn] = probe(idx, y)
    probe_res[g] = {"n": int(len(idx)), "scores": row}
    print(g, len(idx), {k: (round(v, 3) if v is not None else None) for k, v in row.items()}, flush=True)
# random 12-node subsets from the whole network = reference for "a cluster of this size knows nothing special"
probe_res["무작위 12"] = {"n": SIZE, "scores": {tn: float(np.nanmean([probe(rng.choice(c.units, SIZE, replace=False), y) or np.nan for _ in range(5)])) for tn, y in T.items()}}
print("무작위 12", {k: round(v, 3) for k, v in probe_res["무작위 12"]["scores"].items()})

# ---- 3. silencing a cluster: what kind of error
ci = {nm: CLASSES.index(nm) for nm in ["0", "1", "2", "3", "4", "5", "correct"]}
num = {CLASSES.index(str(k)): k for k in range(6)}


def predict():
    out = []
    with torch.no_grad():
        for x, y in batches(vt, sp, 1024, False, device=dev):
            out.append(m(*x).argmax(-1).cpu().numpy())
    return np.concatenate(out)


def off(idx):
    s = [p.detach().clone() for p in (c.kernel, c.recurrent_kernel, c.bias)]
    with torch.no_grad(): c.kernel[:, idx] = 0; c.recurrent_kernel[:, idx] = 0; c.bias[idx] = 0
    p = predict()
    with torch.no_grad():
        for a, b in zip((c.kernel, c.recurrent_kernel, c.bias), s): a.copy_(b)
    return p


y = sp["y"]; is_cnt = np.isin(y, list(num)); is_mc = sp["qtype"] > 0


def errs(p):
    cn = is_cnt & np.isin(p, list(num))
    return {"acc": [float((p[cat == k] == y[cat == k]).mean()) for k in range(8)],
            "count_bias": float(np.mean([num[a] - num[b] for a, b in zip(p[cn], y[cn])])),
            "count_abs_err": float(np.mean([abs(num[a] - num[b]) for a, b in zip(p[cn], y[cn])])),
            "mc_says_correct": [float((p[is_mc & (sp["qtype"] == q)] == ci["correct"]).mean()) for q in (1, 2, 3)],
            "mc_true_correct": [float((y[is_mc & (sp["qtype"] == q)] == ci["correct"]).mean()) for q in (1, 2, 3)]}


base = errs(predict()); sil = {}
for k in range(K):
    if (lab == k).any():
        sil[f"C{k}"] = errs(off(np.where(lab == k)[0]))
        e = sil[f"C{k}"]
        print(f"C{k} off: count bias {e['count_bias']:+.2f} (base {base['count_bias']:+.2f}), |err| {e['count_abs_err']:.2f}, says correct {np.round(e['mc_says_correct'], 3)} (base {np.round(base['mc_says_correct'], 3)})")
json.dump({"run_id": r["run_id"], "categories": CATS, "clusters": lab.tolist(), "probe_targets": list(T), "probe": probe_res, "probe_subset": SIZE,
           "time_profile": time_prof, "gate": (gsum / np.maximum(cnt, 1)[:, None]).tolist() if has_gate else None, "obs_steps": TOBS, "silence_base": base, "silence": sil},
          open(HERE / f"results/figs/roles_{r['run_id']}.json", "w", encoding="utf-8"), ensure_ascii=False)
print("saved")
