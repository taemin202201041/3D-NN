"""Module analysis of trained runs (plan §5.2-5.3). Reads results/activity/<run_id>.npz and weights.

    python module_analysis.py                     node/module metrics for every ok seRNN run -> results/module_metrics.jsonl
    python module_analysis.py --lesion            + lesion test (needs the data cache; slower)
    python module_analysis.py --only <substring>  restrict to run_ids containing the substring

Node level
    TV[t, i]     task variance of node i for question type t (run.py activity_summary)
    share[t, i]  TV[t, i] / Σ_t TV[t, i]      (which type a node serves; sums to 1 over the 4 types)
    pref[i]      argmax_t share; "shared" when max share < SHARE_MIN; "silent" when Σ_t TV is ~0
Module level
    cohesion     mean distance between nodes with the same preferred type / the same under 1,000
                 random relabellings of the specialised nodes (< 1 = type nodes sit together); p = share
                 of relabellings at least as small
    nmi_struct   NMI between structural modules (leading-eigenvector modularity of the top-10% |W|
                 graph, same as metrics.Q) and preferred type, over specialised nodes
    region_align (type_regions runs) share of type-t nodes that lie in region t
Lesion (--lesion)
    For each type t: silence the K nodes with the highest share[t] among engaged nodes (Σ TV above the
    25th percentile), score the test split; repeat with R random sets of K engaged nodes.
    specificity_t = drop of type t − mean drop of the other 3 types (per-option accuracy).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

QT = ["descriptive", "explanatory", "predictive", "counterfactual"]
SHARE_MIN = 0.5
K_LESION = 10
R_RANDOM = 3


def modules(a: np.ndarray) -> np.ndarray:
    """Leading-eigenvector modularity labels (same recursion as metrics._modularity)."""
    k = a.sum(1)
    two_m = k.sum()
    if two_m == 0:
        return np.zeros(len(a), int)
    b = a - np.outer(k, k) / two_m
    groups, final = [np.arange(len(a))], []
    while groups:
        g = groups.pop()
        bg = b[np.ix_(g, g)].copy()
        bg -= np.diag(bg.sum(1))
        vals, vecs = np.linalg.eigh(bg)
        s = np.where(vecs[:, -1] >= 0, 1.0, -1.0)
        if vals[-1] <= 1e-8 or s @ bg @ s <= 1e-8 or abs(s.sum()) == len(s):
            final.append(g)
            continue
        groups += [g[s > 0], g[s < 0]]
    labels = np.empty(len(a), int)
    for i, g in enumerate(final):
        labels[g] = i
    return labels


def nmi(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    c = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(c, (xi, yi), 1)
    p = c / c.sum()
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(px, py)[nz])).sum()
    hx = -(px[px > 0] * np.log(px[px > 0])).sum()
    hy = -(py[py > 0] * np.log(py[py > 0])).sum()
    return float(mi / np.sqrt(hx * hy)) if hx > 0 and hy > 0 else 0.0


def node_level(act) -> dict:
    tv = act["tv"].astype(np.float64)
    tot = tv.sum(0)
    silent = tot <= 1e-6 * max(tot.max(), 1e-12)
    share = np.where(silent, 0.25, tv / np.maximum(tot, 1e-12))
    pref = share.argmax(0)
    spec = (~silent) & (share.max(0) >= SHARE_MIN)
    return {"tv": tv, "tot": tot, "share": share, "pref": pref, "silent": silent, "spec": spec}


def cohesion(coords, pref, spec, rng, n_perm=1000):
    idx = np.flatnonzero(spec)
    if len(idx) < 4:
        return float("nan"), float("nan")
    d = np.sqrt(((coords[idx, None] - coords[None, idx]) ** 2).sum(-1))
    lab = pref[idx]
    off = ~np.eye(len(idx), dtype=bool)

    def stat(l):
        same = (l[:, None] == l[None, :]) & off
        return d[same].mean() if same.any() else np.nan

    obs = stat(lab)
    null = np.array([stat(rng.permutation(lab)) for _ in range(n_perm)])
    return float(obs / np.nanmean(null)), float((null <= obs).mean())


def analyse(run: dict, results_dir: Path) -> dict:
    act = np.load(results_dir / "activity" / f"{run['run_id']}.npz")
    nl = node_level(act)
    coords = act["coords"]
    rng = np.random.default_rng(0)
    coh, p = cohesion(coords, nl["pref"], nl["spec"], rng)
    # second view (11/26): task variance favours descriptive questions (21 answers, varied inputs), so also
    # use the mean |activity| per type. sel[t, i] = mean_abs[t, i] / Σ_t mean_abs; specialised if >= 0.4
    ma = act["mean_abs"].astype(np.float64)
    ma_tot = ma.sum(0)
    alive = ma_tot > 1e-6 * max(ma_tot.max(), 1e-12)
    sel = np.where(alive, ma / np.maximum(ma_tot, 1e-12), 0.25)
    pref_a, spec_a = sel.argmax(0), alive & (sel.max(0) >= 0.4)
    coh_a, p_a = cohesion(coords, pref_a, spec_a, np.random.default_rng(1))
    out_a = {"n_active_meanact": int(alive.sum()), "n_specialised_meanact": int(spec_a.sum()),
             "n_pref_meanact": {QT[t]: int(((pref_a == t) & spec_a).sum()) for t in range(4)},
             "cohesion_meanact": round(coh_a, 4), "cohesion_meanact_p": round(p_a, 4)}
    out = {"run_id": run["run_id"], "experiment": run["experiment"], "name": run["config"]["name"], **out_a,
           "seed": run["config"]["seed"], "dim": run["config"]["layout"]["dim"],
           "n_silent": int(nl["silent"].sum()), "n_specialised": int(nl["spec"].sum()),
           "n_pref": {QT[t]: int(((nl["pref"] == t) & nl["spec"]).sum()) for t in range(4)},
           "mean_max_share": round(float(nl["share"].max(0)[~nl["silent"]].mean()), 4) if (~nl["silent"]).any() else None,
           "cohesion": round(coh, 4), "cohesion_p": round(p, 4)}
    if "w_eff" in act.files:
        aw = np.abs(act["w_eff"]).astype(np.float64)
        off = ~np.eye(len(aw), dtype=bool)
        thr = np.quantile(aw[off], 0.9)
        a = ((aw >= thr) & off & (aw > 0)).astype(float)
        a = np.maximum(a, a.T)
        lab = modules(a)
        sp = nl["spec"]
        out["n_struct_modules"] = int(len(np.unique(lab)))
        out["nmi_struct"] = round(nmi(lab[sp], nl["pref"][sp]), 4)
    if run["config"]["model"].get("type_regions") or run["config"]["model"].get("type_input") == "regions":
        reg = act["regions"]
        sp = nl["spec"]
        out["region_align"] = round(float((nl["pref"][sp] == reg[sp]).mean()), 4) if sp.any() else None
    return out, nl


def lesion_sets(nl, rng):
    engaged = np.flatnonzero(~nl["silent"] & (nl["tot"] >= np.quantile(nl["tot"], 0.25)))
    sets = {}
    for t in range(4):
        order = engaged[np.argsort(-nl["share"][t, engaged], kind="stable")]
        sets[f"type_{QT[t]}"] = np.sort(order[:K_LESION])
    for r in range(R_RANDOM):
        sets[f"random_{r}"] = np.sort(rng.choice(engaged, K_LESION, replace=False))
    return sets


def lesion(run: dict, nl: dict, results_dir: Path, cache: dict) -> dict:
    import keras
    import tensorflow as tf

    from dataset import load, make_tf_dataset
    from metrics import scores
    from run import build, balanced, predict

    cfg = run["config"]
    if "data" not in cache:
        cache["data"] = load(cfg, HERE)
        with tf.device("/CPU:0"):
            cache["vt"] = tf.constant(cache["data"]["video"])
    data, vt = cache["data"], cache["vt"]
    s = data["splits"]
    keras.utils.set_random_seed(int(cfg["seed"]))
    geom, model, _ = build(cfg, data, int(cfg["seed"]))
    test_ds = make_tf_dataset(vt, s["test"], 1024, False, 0)
    model(next(iter(test_ds))[0])
    model.load_weights(results_dir / "weights" / f"{run['run_id']}.weights.h5")

    def score(nodes):
        m = np.ones(model.cell.units, np.float32)
        m[nodes] = 0
        model.cell.node_mask.assign(m)
        sc = scores(predict(model, test_ds), s["test"])
        return [sc[f"{q}_per_option"] for q in QT]

    base = score([])
    sets = lesion_sets(nl, np.random.default_rng(int(cfg["seed"])))
    res = {"intact": base, "sets": {k: v.tolist() for k, v in sets.items()}, "drop": {}}
    for name, nodes in sets.items():
        acc = score(nodes)
        res["drop"][name] = [round(b - a, 4) for a, b in zip(acc, base)]
    spec_t, spec_r = [], []
    for t in range(4):
        d = res["drop"][f"type_{QT[t]}"]
        spec_t.append(d[t] - np.mean([d[j] for j in range(4) if j != t]))
        rs = []
        for r in range(R_RANDOM):
            dr = res["drop"][f"random_{r}"]
            rs.append(dr[t] - np.mean([dr[j] for j in range(4) if j != t]))
        spec_r.append(float(np.mean(rs)))
    res["specificity"] = {QT[t]: round(float(spec_t[t]), 4) for t in range(4)}
    res["specificity_random"] = {QT[t]: round(spec_r[t], 4) for t in range(4)}
    res["specificity_mean"] = round(float(np.mean(spec_t)), 4)
    res["specificity_random_mean"] = round(float(np.mean(spec_r)), 4)
    keras.backend.clear_session()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--lesion", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    results_dir = Path(args.results)
    runs = {}
    for line in (results_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") in ("ok", "nan") and r.get("files", {}).get("activity") and args.only in r["run_id"] and (results_dir / "activity" / f"{r['run_id']}.npz").exists():
                runs[r["run_id"]] = r
    out_path = results_dir / ("module_metrics_lesion.jsonl" if args.lesion else "module_metrics.jsonl")
    done = set()
    if args.lesion and out_path.exists():
        done = {json.loads(l)["run_id"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    rows = []
    cache: dict = {}
    for rid, r in runs.items():
        if rid in done:
            continue
        row, nl = analyse(r, results_dir)
        if args.lesion and r["config"]["model"].get("cell", "sernn") == "sernn":
            row["lesion"] = lesion(r, nl, results_dir, cache)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(rid, "specificity", row["lesion"]["specificity_mean"], "random", row["lesion"]["specificity_random_mean"], flush=True)
        rows.append(row)
    if not args.lesion:
        out_path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        for x in rows:
            print(x["run_id"][:50], {k: x.get(k) for k in ("n_specialised", "cohesion", "cohesion_p", "nmi_struct", "region_align")})


if __name__ == "__main__":
    main()
