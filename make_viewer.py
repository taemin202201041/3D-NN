"""Collect every results/figs/nodes_*.json (written by viz_nodes.py) into results/viewer/runs.json for the node viewer page.
usage: python make_viewer.py"""
import glob
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
out = HERE / "results" / "viewer"
out.mkdir(parents=True, exist_ok=True)
runs = []
for f in sorted(glob.glob(str(HERE / "results/figs/nodes_*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    if "info" not in d:
        continue
    r3 = lambda a: [[round(float(x), 3) for x in row] for row in a]
    runs.append({"run_id": d["run_id"], "split": d["split"], "info": d["info"], "accuracy": d["accuracy"], "categories": d["categories"],
                 "start": r3(d["coords_start"]), "end": r3(d["coords_end"]),
                 "usage": [round(float(x), 4) for x in d["overall_usage"]], "relative": r3(d["relative_usage"]),
                 "clusters": d["clusters"], "Q": round(float(d["modularity"]), 4), "cluster_table": r3(d["cluster_by_category"]),
                 "edges": d["edges"]})
    rf = HERE / f"results/figs/roles_{d['run_id']}.json"            # cluster_roles.py output (time profile, probing, silencing errors)
    if rf.exists():
        ro = json.load(open(rf, encoding="utf-8"))
        runs[-1]["roles"] = {"time": {k: [[round(x, 3) for x in row] for row in v] for k, v in ro["time_profile"].items()}, "obs": ro["obs_steps"],
                             "probe": ro["probe"], "gate": ro.get("gate"), "base": ro["silence_base"], "silence": ro["silence"]}
(out / "runs.json").write_text(json.dumps(runs, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(f"{len(runs)} runs -> {out / 'runs.json'}")
# self-contained page: data embedded, no network request, no WebGL
tf = HERE / "results/time_cores.json"
page = (HERE / "viewer_template.html").read_text(encoding="utf-8")
page = page.replace("/*RUNS*/[]", json.dumps(runs, ensure_ascii=False, separators=(",", ":")))
page = page.replace("/*TIME*/null", tf.read_text(encoding="utf-8") if tf.exists() else "null")
(out / "node_viewer.html").write_text(page, encoding="utf-8")
