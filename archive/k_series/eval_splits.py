"""Train / validation / test accuracy (4-type mean and each type) of finished runs, from the saved best-epoch weights (no training).
usage: python eval_splits.py <run prefix> [<run prefix> ...]   -> results/figs/splits_acc.json (merged)"""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
import run as RUN
from dataset import load
from layout import Geometry
from metrics import scores
from model import SeRNN

HERE = Path(__file__).resolve().parent
out = HERE / "results/figs/splits_acc.json"
res = json.load(open(out, encoding="utf-8")) if out.exists() else {}
KEYS = ("descriptive_per_option", "explanatory_per_question", "predictive_per_question", "counterfactual_per_question")
vt, data = None, None
for pre in sys.argv[1:]:
    f = sorted(glob.glob(str(HERE / "results/runs" / (pre + "*.json"))))[0]
    r = json.load(open(f, encoding="utf-8")); cfg = r["config"]
    if data is None or data["_key"] != (tuple(cfg["data"]["train_scenes"]), cfg["data"].get("nsdr_source")):
        data = load(cfg, HERE); data["_key"] = (tuple(cfg["data"]["train_scenes"]), cfg["data"].get("nsdr_source"))
        vt = torch.from_numpy(data["video"]).to(RUN.dev)
    if data["meta"].get("attr_word_ids") is not None: cfg["model"]["attr_word_ids"] = data["meta"]["attr_word_ids"]
    geom = Geometry(cfg, RUN.dev)
    m = SeRNN(cfg, geom, data["video"].shape[2], data["splits"]["train"]["q"].shape[1], int(cfg["seed"]), emb=data["meta"].get("emb")).to(RUN.dev)
    ck = torch.load(HERE / r["files"]["weights"], map_location=RUN.dev, weights_only=False)
    m.load_state_dict(ck["model"]); geom.set_coords(ck["coords"]); m.eval()
    row = {}
    for sp in ("train", "val", "test"):
        s = data["splits"][sp]
        sc = scores(RUN.evaluate(m, vt, s)[0], s)
        row[sp] = {"types": [sc[k] for k in KEYS], "mean": float(np.mean([sc[k] for k in KEYS]))}
    res[r["run_id"]] = row
    print(r["run_id"], {k: round(v["mean"], 3) for k, v in row.items()}, flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
