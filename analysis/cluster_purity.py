"""Cluster purity of node-ablation results + permutation null (2000 shuffles of cluster labels, sizes fixed).
Specialist node = largest category drop > 0.01 and > 50% of its total drop; groups: count/exist, attributes, explanatory, pred/cf.
usage (repo root): python -X utf8 analysis/cluster_purity.py <run prefix> ...   (reads results/figs/ablate_<prefix>*.json)"""
import json, glob, sys, numpy as np
G = np.array([0,0,1,1,1,2,3,3])
def purity(lab, spec_g):
    tot = 0; hit = 0
    for k in np.unique(lab):
        g = spec_g[(lab == k) & (spec_g >= 0)]
        if len(g): hit += np.bincount(g).max(); tot += len(g)
    return hit / max(tot, 1), tot
for pat in sys.argv[1:]:
  for f in sorted(glob.glob(f"results/figs/ablate_{pat}*.json")):
    d = json.load(open(f, encoding="utf-8"))
    dr = np.clip(np.array(d["drop"])[1:] if len(d["drop"]) == 101 else np.array(d["drop"]), 0, None)
    lab = np.array(d["clusters"])
    m = dr.max(1); share = m / np.maximum(dr.sum(1), 1e-9)
    sg = np.where((m > 0.01) & (share > 0.5), G[dr.argmax(1)], -1)
    p, n = purity(lab, sg)
    rng = np.random.default_rng(0); null = np.array([purity(rng.permutation(lab), sg)[0] for _ in range(2000)])
    print(f"{d['run_id'][:-9]:48s} spec={n:3d} purity={p:.2f} null={null.mean():.2f} p={(null >= p).mean():.3f} sizes={np.bincount(lab).tolist()}")
