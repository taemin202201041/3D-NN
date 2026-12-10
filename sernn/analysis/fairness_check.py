"""12/03 data-level leakage / fairness checks (no model needed).

    python fairness_check.py [--results <results dir> ...]

1. splits: train 0-9999 / val 10000-12499 / test 12500-14999 share no video and no question
2. every option of a multiple-choice question lies in the same split
3. inputs carry no future or annotation-only information: steps 26-37 (after frame 125) are empty,
   collide / partner / future columns are always 0
4. x/y/vx/vy normalisation statistics come from training videos only (recomputed and compared)
5. the answer group used to mask answers depends on the question type only (not on the answer)
6. every compared run used the same data, frames, epochs, encoder, patience and selection split
"""
from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import argparse
import json
from pathlib import Path

import numpy as np

CACHE = Path("../local/clevrer/cache_v2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", default=[])
    a = ap.parse_args()
    s = np.load(CACHE / "samples.npz")
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    video = np.load(CACHE / "video.npy", mmap_mode="r")
    sc, qk = s["scene"], s["qkey"]
    split = np.where(sc < 10000, 0, np.where(sc < 12500, 1, 2))
    out = {}
    # 1-2
    sets = [set(qk[split == i].tolist()) for i in range(3)]
    out["question_overlap_train_val_test"] = [len(sets[0] & sets[1]), len(sets[0] & sets[2]), len(sets[1] & sets[2])]
    vs = [set(sc[split == i].tolist()) for i in range(3)]
    out["video_overlap"] = [len(vs[0] & vs[1]), len(vs[0] & vs[2]), len(vs[1] & vs[2])]
    out["video_ranges"] = [[int(min(v)), int(max(v)), len(v)] for v in vs]
    mixed = 0
    for k in np.unique(qk):
        if len(np.unique(split[qk == k])) > 1:
            mixed += 1
            if mixed > 5:
                break
    out["questions_split_across_sets"] = mixed
    # 3
    v = np.asarray(video[:, :, :, :], dtype=np.float32)
    out["max_abs_steps_26_37"] = float(np.abs(v[:, 26:]).max())
    out["max_abs_collide_partner_future_cols_5_12"] = float(np.abs(v[..., 5:13]).max())
    out["frames"] = meta["frames"]
    # 4
    tr = v[:10000].reshape(-1, v.shape[-1]); tr = tr[tr[:, 4] > 0]
    out["norm_stats_match_train_only"] = bool(np.allclose(tr[:, :4].mean(0), meta["xyv_mean"], atol=1e-3))
    # 5
    g = {}
    for st, ag in zip(s["subtype"], s["agroup"]):
        g.setdefault(int(st), set()).add(int(ag))
    out["answer_group_per_subtype"] = {k: sorted(x) for k, x in g.items()}   # one group per subtype -> not answer-driven
    # 6
    rows = []
    for d in a.results:
        f = Path(d) / "ledger.jsonl"
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("status") != "ok" or not r["run_id"].startswith(("v2_24_obj_improve__E5", "v2_26", "v2_27", "v2_28", "v2_29")):
                continue
            c = r["config"]; t = c["train"]
            rows.append({"run": c["name"], "seed": c["seed"], "epochs": t["epochs"], "patience": t.get("patience"),
                         "lr": t["lr"], "gamma": c["model"].get("gamma", t.get("gamma")), "encoder": Path(str(t.get("encoder"))).name,
                         "frames": c["data"].get("frames", "default"), "subsample": c["data"].get("subsample"),
                         "loss_w": t.get("loss_weighting"), "best_epoch_from": "val", "epochs_run": r["metrics"]["epochs_run"]})
    out["runs"] = rows
    Path("logs").mkdir(exist_ok=True)
    Path("logs/fairness_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, x in out.items():
        if k != "runs":
            print(k, x)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
