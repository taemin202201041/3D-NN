"""Entry point: input -> training -> answer scoring -> JSON / JSONL.

    python run.py --exp config/e01_example.json            run every variant x seed of an experiment
    python run.py --exp config/e01_example.json --dry-run  list the runs without training
    python run.py --set train.epochs=2 --set data.subsample=0.02 --name smoke   one run from base.json
    python run.py --overview                               rebuild results/RESULTS.md from the ledger

Experiment file:
    {"experiment": "e01_example", "description": "...",
     "set": {"train.epochs": 30},                       applied to every run
     "variants": [{"name": "d3", "layout.dim": 3}, ...],  one condition each (dotted keys)
     "seeds": [1, 2, 3]}
Runs already in the ledger with status ok are skipped unless --rerun.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import results as R  # noqa: E402


def set_path(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def load_base() -> dict:
    return json.loads((HERE / "config" / "base.json").read_text(encoding="utf-8"))


def expand(args) -> list[dict]:
    base = load_base()
    if args.exp:
        exp = json.loads(Path(args.exp).read_text(encoding="utf-8"))
    else:
        exp = {"experiment": args.name or "adhoc", "variants": [{"name": args.name or "adhoc"}],
               "seeds": [base["seed"]]}
    common = dict(exp.get("set", {}))
    for s in args.set:
        k, v = s.split("=", 1)
        common[k] = parse_value(v)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else exp.get("seeds", [base["seed"]])
    runs = []
    for seed in seeds:
        for var in exp["variants"]:
            if args.only and var.get("name") not in args.only.split(","):
                continue
            cfg = copy.deepcopy(base)
            cfg["experiment"] = exp["experiment"]
            for k, v in {**common, **{k: v for k, v in var.items() if k != "name"}}.items():
                set_path(cfg, k, v)
            cfg["seed"] = seed
            cfg["name"] = var.get("name", "run")
            cfg["run_id"] = f"{exp['experiment']}__{cfg['name']}__s{seed}__{R.config_hash(cfg)}"
            runs.append(cfg)
    return runs, base


# ---------------------------------------------------------------------- training helpers
def make_callbacks(model, geom, keep, nan_epochs, set_cfg=None):
    import keras

    class Keeper(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            if any(isinstance(v, float) and not np.isfinite(v) for v in logs.values()):
                nan_epochs.append(epoch + 1)
                self.model.stop_training = True
                return
            geom.on_epoch_end(epoch)
            acc = logs.get("val_accuracy", -1.0)
            if acc > keep["best_acc"]:
                keep.update(best_acc=acc, best_epoch=epoch + 1, weights=self.model.get_weights(),
                            best_logs=dict(logs), coords=getattr(geom, "coords_numpy", lambda: None)())
            print(f"  epoch {epoch + 1}: " + " ".join(f"{k}={v:.4f}" for k, v in logs.items()), flush=True)

    cbs = [Keeper()]
    if set_cfg:
        cbs.append(SetRewire(model, **set_cfg))
    return cbs


def SetRewire(model, keep_ratio: float, rewire: float, seed: int, epochs: int):
    """SET: after each epoch drop the weakest `rewire` share of active edges and regrow as many at random."""
    import keras

    class _Set(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.rng = np.random.default_rng(seed)

        def on_epoch_end(self, epoch, logs=None):
            if epoch + 1 >= epochs:
                return
            cell = model.cell
            m = cell.rec_mask.numpy().ravel()
            w = cell.recurrent_kernel.numpy().ravel()
            act, ina = np.flatnonzero(m > 0), np.flatnonzero(m == 0)
            n = max(1, int(round(len(act) * rewire)))
            drop = act[np.argsort(np.abs(w[act]), kind="stable")[:n]]
            grow = self.rng.choice(ina, size=min(n, len(ina)), replace=False)
            scale = float(np.std(w[act])) or 0.05
            m[drop], m[grow] = 0.0, 1.0
            w[drop], w[grow] = 0.0, self.rng.normal(0, scale, size=len(grow))
            shape = cell.rec_mask.shape
            cell.rec_mask.assign(m.reshape(shape))
            cell.recurrent_kernel.assign(w.reshape(shape))

    return _Set()


def _rel(p: Path) -> str:
    """Path relative to the model folder when possible (results may live elsewhere, e.g. Google Drive)."""
    try:
        return str(p.relative_to(HERE))
    except ValueError:
        return str(p)


def resolve_from_run(spec: str, cfg: dict, results_dir: Path) -> str:
    """'match:<experiment>' -> the ok dense run of that experiment with the same seed and layout.dim
    (autapse off, no pruning). Anything else is taken as a run_id."""
    if not spec.startswith("match:"):
        return spec
    exp = spec.split(":", 1)[1]
    hits = []
    for line in (results_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line) if line.strip() else {}
        c = r.get("config", {})
        if (r.get("status") == "ok" and r.get("experiment") == exp and c.get("seed") == cfg["seed"]
                and c["layout"]["dim"] == cfg["layout"]["dim"] and not c["model"]["autapse_only"]
                and c["prune"]["method"] == "none"):
            hits.append(r["run_id"])
    if not hits:
        raise FileNotFoundError(f"no dense run for {spec} seed={cfg['seed']} dim={cfg['layout']['dim']}")
    return hits[-1]


def prune_mask(w_eff: np.ndarray, method: str, keep_ratio: float, rng) -> np.ndarray:
    n = w_eff.size
    k = int(round(keep_ratio * n))
    flat = np.zeros(n, np.float32)
    if method in ("magnitude", "set"):
        idx = np.argsort(-np.abs(w_eff).ravel(), kind="stable")[:k]
    elif method == "random":
        idx = rng.choice(n, size=k, replace=False)
    else:
        raise NotImplementedError(f"prune.method={method} is not implemented yet (planned: l0, group_lasso)")
    flat[idx] = 1.0
    return flat.reshape(w_eff.shape)


def fit(model, train_ds, val_ds, epochs, geom, nan_epochs, set_cfg=None):
    keep = {"best_acc": -1.0, "best_epoch": 0, "weights": None, "best_logs": {}, "coords": None}
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=0,
                     callbacks=make_callbacks(model, geom, keep, nan_epochs, set_cfg))
    if keep["weights"] is not None:
        model.set_weights(keep["weights"])
        if keep["coords"] is not None:
            geom.set_coords(keep["coords"])
    return keep, {k: [round(float(x), 5) for x in v] for k, v in hist.history.items()}


def predict(model, ds, with_logits=False):
    logits = model.predict(ds, verbose=0)
    return (logits.argmax(-1), logits) if with_logits else logits.argmax(-1)


def loss_profile(logits: np.ndarray, y: np.ndarray) -> dict:
    """Per-sample cross-entropy summary. A few exploding samples (unbounded ReLU state) can make the
    MEAN loss huge while accuracy is unaffected, so the median and tail are recorded too."""
    z = logits.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    ce = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1)))
    return {"median": round(float(np.median(ce)), 5), "mean": round(float(ce.mean()), 5),
            "frac_gt10": round(float((ce > 10).mean()), 6), "max": round(float(ce.max()), 3),
            "max_abs_logit": round(float(np.abs(logits[logits > -1e8]).max()), 3)}  # ignore answer-mask -1e9


# ---------------------------------------------------------------------- one run
def run_one(cfg: dict, base: dict, data: dict, vt) -> dict:
    import keras
    import tensorflow as tf

    from dataset import make_tf_dataset
    from layout import Geometry
    from metrics import baselines, scores, structure
    from model import SeRNN, communicability_np
    from questions import N_CLASSES

    t0 = time.time()
    seed = int(cfg["seed"])
    keras.utils.set_random_seed(seed)
    results_dir = HERE / cfg["paths"]["results_dir"]
    tr, m, pr = cfg["train"], cfg["model"], cfg["prune"]
    s = data["splits"]
    geom = Geometry(cfg)
    steps, d_video = data["video"].shape[1], data["video"].shape[2]
    d_q = s["train"]["q"].shape[1]
    model = SeRNN(cfg, geom, d_video, d_q, steps, seed)
    train_ds = make_tf_dataset(vt, s["train"], tr["batch"], True, seed)
    val_ds = make_tf_dataset(vt, s["val"], 1024, False, 0)
    test_ds = make_tf_dataset(vt, s["test"], 1024, False, 0)
    model.compile(optimizer=keras.optimizers.Adam(tr["lr"], clipnorm=tr["clipnorm"]), jit_compile=False)  # expm loop cannot be XLA-compiled (GPU auto-jit)
    model(next(iter(val_ds))[0])  # build
    from topology import topology_mask
    base_mask, topo_info = topology_mask(m.get("topology", "full"), np.asarray(geom.coords0),
                                         m.get("topology_cfg", {}), seed)
    if m["autapse_only"]:
        base_mask = np.eye(m["units"], dtype=np.float32)
    model.cell.rec_mask.assign(base_mask)
    nan_epochs: list[int] = []
    history, prune_info = {}, {"method": pr["method"]}

    if pr["method"] != "none" and pr.get("from_run"):
        src = resolve_from_run(pr["from_run"], cfg, results_dir)
        model.load_weights(results_dir / "weights" / f"{src}.weights.h5")
        model.cell.rec_mask.assign(base_mask)
        keep = {"best_epoch": 0, "best_logs": {}}
        prune_info["dense_source"] = src
    else:
        print(f"[{cfg['run_id']}] training {tr['epochs']} epochs", flush=True)
        keep, history = fit(model, train_ds, val_ds, tr["epochs"], geom, nan_epochs)

    if pr["method"] != "none" and not nan_epochs:
        pre = scores(predict(model, val_ds), s["val"])
        w_eff = model.cell.effective_recurrent().numpy()
        mask = prune_mask(w_eff, pr["method"], pr["keep_ratio"], np.random.default_rng(seed)) * base_mask
        model.cell.rec_mask.assign(mask)
        prune_info.update(keep_ratio=pr["keep_ratio"], edges_kept=int(mask.sum()),
                          val_before_prune=pre["acc_all"],
                          val_after_prune_no_retrain=scores(predict(model, val_ds), s["val"])["acc_all"],
                          retrain_epochs=pr["retrain_epochs"], schedule=pr["schedule"])
        if pr["retrain_epochs"] > 0:
            model.compile(optimizer=keras.optimizers.Adam(tr["lr"], clipnorm=tr["clipnorm"]), jit_compile=False)  # expm loop cannot be XLA-compiled (GPU auto-jit)
            set_cfg = (dict(keep_ratio=pr["keep_ratio"], rewire=pr["set_rewire"], seed=seed,
                            epochs=pr["retrain_epochs"]) if pr["method"] == "set" else None)
            print(f"[{cfg['run_id']}] retraining {pr['retrain_epochs']} epochs after pruning", flush=True)
            keep, h2 = fit(model, train_ds, val_ds, pr["retrain_epochs"], geom, nan_epochs, set_cfg)
            history = {**{f"dense_{k}": v for k, v in history.items()}, **h2}

    vp, vl = predict(model, val_ds, with_logits=True)
    val_scores = scores(vp, s["val"])
    val_eval = model.evaluate(val_ds, verbose=0, return_dict=True)
    profile = {"val": loss_profile(vl, s["val"]["y"])}
    test_scores, test_eval = {}, {}
    if cfg["eval"]["test"]:
        tp, tl = predict(model, test_ds, with_logits=True)
        test_scores = scores(tp, s["test"])
        test_eval = model.evaluate(test_ds, verbose=0, return_dict=True)
        profile["test"] = loss_profile(tl, s["test"]["y"])
    del vl
    w_eff = model.cell.effective_recurrent().numpy()
    struct = structure(w_eff, geom.distance_numpy(), cfg["eval"]["edge_threshold"],
                       lambda a: communicability_np(a, cfg["reg"]["eps"]))
    (results_dir / "weights").mkdir(parents=True, exist_ok=True)
    wpath = results_dir / "weights" / f"{cfg['run_id']}.weights.h5"
    model.save_weights(wpath)
    files = {"weights": _rel(wpath)}
    coords = getattr(geom, "coords_numpy", None)
    if coords is not None:
        cpath = results_dir / "coords" / f"{cfg['run_id']}.npy"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        np.save(cpath, coords())
        files["coords"] = _rel(cpath)

    bl = keep.get("best_logs", {})
    n_params = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    d = cfg["data"]
    record = {
        "schema": R.SCHEMA, "run_id": cfg["run_id"], "experiment": cfg["experiment"], "team": cfg["team"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": R.git_commit(HERE), "code_hash": R.code_hash(HERE),
        "config_hash": R.config_hash(cfg), "status": "nan" if nan_epochs else "ok",
        "changed": R.diff(base, cfg), "config": cfg,
        "data": {"perception": d["perception"], "encoder": d["encoder"],
                 "splits": {k: d[f"{k}_scenes"] for k in ("train", "val", "test")},
                 "n_scenes": {k: s[k]["n_scenes"] for k in s},
                 "n_samples": {k: int(len(s[k]["y"])) for k in s},
                 "question_types": d["question_types"], "question_encoding": d["question_encoding"],
                 "question_at": d["question_at"], "frames": d["frames"], "steps": int(steps),
                 "frame_index": data["meta"].get("frame_index"), "slots": d["slots"], "features_per_object": len(data["meta"]["features"]),
                 "input_dim": int(d_video + d_q), "mask_offscreen": d["mask_offscreen"]},
        "model": {"units": m["units"], "layout": geom.summary(), "activation": m["activation"],
                  "init": m["init"], "lags": m["lags"], "leak_alpha": m["leak_alpha"], "io": m["io"],
                  "autapse_only": m["autapse_only"], "answer_mask": m["answer_mask"], "topology": topo_info,
                  "edges_allowed": int(base_mask.sum()),
                  "directed_edges": True, "trainable_params": n_params,
                  "reg": cfg["reg"], "optimizer": tr["optimizer"], "lr": tr["lr"], "clipnorm": tr["clipnorm"],
                  "batch": tr["batch"], "epochs": tr["epochs"], "input_noise": m["input_noise"]},
        "prune": prune_info,
        "metrics": {
            "best_epoch": keep.get("best_epoch"), "epochs_run": len(history.get("loss", [])),
            "nan_epochs": nan_epochs,
            "loss": {"train_task": bl.get("task_loss"), "train_penalty": bl.get("penalty"),
                     "train_total": bl.get("loss"), "val_task": val_eval.get("task_loss"),
                     "val_penalty": val_eval.get("penalty"), "test_task": test_eval.get("task_loss"),
                     "per_sample": profile},
            "val": val_scores, "test": test_scores,
            "baselines": {"val": baselines(s["train"], s["val"], N_CLASSES),
                          "test": baselines(s["train"], s["test"], N_CLASSES) if test_scores else {}}},
        "structure": struct, "history": history, "files": files,
        "seconds": round(time.time() - t0, 1), "versions": R.versions(),
        "test_evaluated": bool(test_scores), "note": cfg.get("note", ""),
    }
    record = json.loads(json.dumps(record, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    R.save(results_dir, record)
    print(f"[{cfg['run_id']}] done in {record['seconds']}s  val={val_scores['acc_all']}  "
          f"test={test_scores.get('acc_all')}", flush=True)
    keras.backend.clear_session()
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--name")
    ap.add_argument("--only")
    ap.add_argument("--seeds")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--overview", action="store_true")
    ap.add_argument("--max-runs", type=int, default=0, help="run at most N pending runs, then exit")
    args = ap.parse_args()
    base = load_base()
    results_dir = HERE / base["paths"]["results_dir"]
    if args.overview:
        R.overview(results_dir)
        return
    runs, base = expand(args)
    done = set() if args.rerun else R.done_ids(results_dir)
    todo = [c for c in runs if c["run_id"] not in done]
    if args.max_runs:
        todo = todo[: args.max_runs]
    for c in runs:
        print(("skip " if c["run_id"] in done else "run  ") + c["run_id"], flush=True)
    if args.dry_run or not todo:
        return
    import tensorflow as tf

    from dataset import load

    tensors = {}
    failed = 0
    for cfg in todo:
        data = load(cfg, HERE)  # cached in-process after the first call
        if id(data["video"]) not in tensors:
            tensors.clear()
            # keep the video table on the CPU: tf.data map functions run on the CPU and cannot
            # gather from a GPU-resident constant (fails on Colab GPU with InvalidArgumentError)
            with tf.device("/CPU:0"):
                tensors[id(data["video"])] = tf.constant(data["video"])
        vt = tensors[id(data["video"])]
        try:
            run_one(cfg, base, data, vt)
        except Exception as e:  # keep the queue going; record the failure
            import traceback
            traceback.print_exc()
            R.save(results_dir, {"schema": R.SCHEMA, "run_id": cfg["run_id"], "experiment": cfg["experiment"],
                                 "team": cfg["team"], "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "status": "failed", "changed": R.diff(base, cfg), "config": cfg,
                                 "metrics": {}, "structure": {}, "note": repr(e)[:2000]})
            failed += 1
    if failed:
        sys.exit(1)  # lets queue scripts / the Colab loop stop instead of retrying the same run forever


if __name__ == "__main__":
    main()
