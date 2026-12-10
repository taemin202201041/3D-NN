"""Build the 3D result viewer (viewer/viewer_data.json + viewer/결과_시각화.html).

    python make_viewer.py        (report_v2.py calls it every 10 minutes, so new runs appear by themselves)

For every finished run that has an activity file (Colab account 1 mirror, account 2 mirror, local runs):
  coords [100, 3] (2D layouts get z = 0), cluster per node, test scores, and per-node "usage":
    total    mean |activity| over all test samples (4 question types averaged by sample count)
    4 types  mean |activity| per question type (descriptive, explanatory, predictive, counterfactual)
    8 cats   first-order contribution |d log p / d gain| per category, when contrib.py has analysed the run
  edges (12/03): signal flow i -> j = mean |activity of i| x |W_ij| (self-connections left out). Only used edges
         are stored: flow >= 1% of the run's largest flow, at most 1500, as [i, j, |W_ij|]; the page recomputes the
         flow for the selected measure and colours edges by it like the nodes.
The HTML embeds the data, so the local file opens offline; the published page fetches viewer_data.json.
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import json
from pathlib import Path

import numpy as np

HERE = _ROOT  # sernn/
OUT = HERE / "viewer"
G1 = Path("G:/내 드라이브/딥러닝_1팀_CLEVRER/정적_모듈화_v2/results_계정1")     # Drive sync of account 1 (newest)
SOURCES = [("계정1", G1 if G1.exists() else HERE / "results_mirror" / "results_계정1"),
           ("계정1", HERE / "results_mirror" / "results_계정1"),
           ("계정2", HERE / "results_mirror" / "results_계정2_9"), ("계정2", HERE / "results_mirror" / "results_계정2"),
           ("로컬", HERE / "results_local")]
EDGE_MIN, EDGE_CAP = 0.01, 1500     # edge kept when its signal flow >= 1% of the run's largest flow (at most 1500)
CATS = ["개수", "존재", "색", "모양", "재질", "설명", "예측", "반사실"]
TYPES = ["서술", "설명", "예측", "반사실"]


def ledger(res: Path):
    f = res / "ledger.jsonl"
    rows = []
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return rows


def r3(a):
    return np.round(np.asarray(a, float), 3).tolist()


def build():
    runs, seen = [], set()
    for src, res in SOURCES:
        for r in ledger(res):
            if r.get("status") != "ok" or r["run_id"] in seen:
                continue
            act_f = res / "activity" / f"{r['run_id']}.npz"
            if not act_f.exists():
                continue
            a = np.load(act_f)
            c = a["coords"].astype(float)
            if c.shape[1] == 2:
                c = np.concatenate([c, np.zeros((len(c), 1))], 1)
            ma = a["mean_abs"].astype(float)                       # [4, 100]
            n = a["n"].astype(float) if "n" in a.files else np.ones(4)
            total = (ma * n[:, None]).sum(0) / max(n.sum(), 1)
            usage = {"전체": r3(total)}
            for t in range(4):
                usage[TYPES[t]] = r3(ma[t])
            con = res / "contrib" / f"{r['run_id']}.json"
            if con.exists():
                attr = np.array(json.loads(con.read_text(encoding="utf-8"))["attribution_node"])
                for k in range(8):
                    usage[f"기여·{CATS[k]}"] = np.round(attr[k], 5).tolist()
            edges = []
            if "w_eff" in a.files:
                aw = np.abs(a["w_eff"]).astype(float)
                np.fill_diagonal(aw, 0)
                flow = total[:, None] * aw                           # h @ W: row i sends to column j
                if flow.max() > 0:
                    ii, jj = np.nonzero(flow >= EDGE_MIN * flow.max())
                    order = np.argsort(-flow[ii, jj])[:EDGE_CAP]
                    edges = [[int(ii[k]), int(jj[k]), round(float(aw[ii[k], jj[k]]), 4)] for k in order]
            t = r["metrics"]["test"]
            cfg = r["config"]
            dyn = (cfg.get("layout", {}).get("dynamic") or {}).get("method", "fixed")
            seen.add(r["run_id"])
            runs.append({
                "id": r["run_id"], "src": src, "exp": r["experiment"], "name": cfg["name"], "seed": cfg["seed"],
                "core": cfg["model"].get("core", "sernn"), "layout": cfg["layout"].get("kind"), "dim": cfg["layout"].get("dim"),
                "dynamic": dyn, "time": r.get("timestamp", ""),
                "score": {"mean4": t.get("mean4"), "서술": t.get("descriptive_per_option"),
                          "설명": t.get("explanatory_per_question"), "예측": t.get("predictive_per_question"),
                          "반사실": t.get("counterfactual_per_question")},
                "coords": r3(c), "cluster": np.asarray(a["regions"]).astype(int).tolist(),
                "usage": usage, "edges": edges})
    runs.sort(key=lambda x: (x["src"], x["time"]))
    return runs


def main():
    OUT.mkdir(exist_ok=True)
    runs = build()
    data = json.dumps(runs, ensure_ascii=False, separators=(",", ":"))
    (OUT / "viewer_data.json").write_text(data, encoding="utf-8")
    page = (Path(__file__).resolve().parent / "viewer_template.html").read_text(encoding="utf-8")
    inline = page.replace("/*INLINE_DATA*/", f"window.VIEWER_DATA = {data};")
    (OUT / "결과_시각화.html").write_text(inline, encoding="utf-8")
    (OUT / "index.html").write_text(inline, encoding="utf-8")       # published version: data inline too (fetch failed in the artifact)
    print(f"viewer: {len(runs)} runs -> {OUT}")


if __name__ == "__main__":
    main()
