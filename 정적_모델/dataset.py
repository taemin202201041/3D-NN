"""Cache building and loading.

Cache (built once, shared by every run with the same perception/frames/steps):
    video_raw.npy   float16 [n_scenes, T, SLOTS, F]   output of perception.perceive(scene)
    samples.npz     question samples of every scene (see questions.encode_videos)
    meta.json       vocab, classes, features, train statistics for standardisation

Loading applies the run-time choices (standardise continuous features with train statistics,
hide off-screen objects, select splits, subsample) without rebuilding the cache.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import perception as P
import questions as Q

N_SCENES = 15000  # official train 0-9999 + official validation 10000-14999 (answers/programs exist)


def cache_dir(cfg: dict, here: Path) -> Path:
    d = cfg["data"]
    base = (here / cfg["paths"]["cache_dir"]).resolve()
    return base / f"{d['perception']}_f{d['frames']}_t{d['steps']}_k{d['slots']}"


def build_cache(cfg: dict, here: Path) -> Path:
    out = cache_dir(cfg, here)
    if (out / "meta.json").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    root = (here / cfg["paths"]["clevrer_root"]).resolve()
    qdir = root / cfg["paths"].get("questions_dir", "raw")
    adir = root / cfg["paths"].get("annotations_dir", "annotations")
    missing = [str(x) for x in [qdir / "train.json", qdir / "validation.json",
                                adir / "annotation_00000-01000", adir / "annotation_14000-15000"] if not x.exists()]
    if missing and cfg["data"]["perception"] == "annotation":
        raise FileNotFoundError("CLEVRER files not found. Set paths.clevrer_root / questions_dir / annotations_dir "
                                "in config/base.json. Missing: " + ", ".join(missing))
    perc = P.make_perception(cfg, root)
    t0 = time.time()
    video = np.lib.format.open_memmap(out / "video_raw.npy", mode="w+", dtype=np.float16,
                                      shape=(N_SCENES, perc.steps, perc.slots, P.F))
    for s in range(N_SCENES):
        video[s] = perc.perceive(s)
        if s % 1000 == 999:
            print(f"[cache] perceived {s + 1}/{N_SCENES} scenes ({time.time() - t0:.0f}s)", flush=True)
    video.flush()
    train_q = json.loads((qdir / "train.json").read_text(encoding="utf-8"))
    val_q = json.loads((qdir / "validation.json").read_text(encoding="utf-8"))
    vocab = Q.build_vocab([train_q])
    unseen = set(Q.build_vocab([val_q])) - set(vocab)
    if unseen:
        raise ValueError(f"tokens in validation.json not in train vocab: {sorted(unseen)}")
    samples = Q.encode_videos(train_q + val_q, vocab)
    np.savez(out / "samples.npz", **samples)
    # standardisation statistics: continuous features of present objects in train scenes 0-8999
    tr = np.asarray(video[:9000], np.float32).reshape(-1, P.F)
    tr = tr[tr[:, P.I_PRESENT] > 0]
    mean = tr[:, P.CONTINUOUS].mean(0)
    std = tr[:, P.CONTINUOUS].std(0) + 1e-6
    meta = {"vocab": vocab, "classes": Q.CLASSES, "groups": Q.GROUPS, "qtypes": Q.QTYPES,
            "subtypes": Q.SUBTYPES, "features": P.FEATURES, "continuous": P.CONTINUOUS,
            "cont_mean": mean.tolist(), "cont_std": std.tolist(), "n_scenes": N_SCENES,
            "steps": perc.steps, "frame_index": perc.idx.tolist(), "slots": perc.slots, "perception": perc.name,
            "n_samples": int(len(samples["y"])), "built_seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[cache] done: {out} ({time.time() - t0:.0f}s)", flush=True)
    return out


_CACHE: dict = {}


def load(cfg: dict, here: Path) -> dict:
    """Returns video [n_scenes, T, SLOTS*F] float16 and per-split sample dicts."""
    d = cfg["data"]
    path = build_cache(cfg, here)
    key = (str(path), d["mask_offscreen"])
    if key not in _CACHE:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        raw = np.load(path / "video_raw.npy", mmap_mode="r")
        mean = np.asarray(meta["cont_mean"], np.float32)
        std = np.asarray(meta["cont_std"], np.float32)
        video = np.empty((raw.shape[0], raw.shape[1], raw.shape[2] * raw.shape[3]), np.float16)
        for lo in range(0, raw.shape[0], 1000):
            x = np.asarray(raw[lo:lo + 1000], np.float32)
            x[..., P.CONTINUOUS] = (x[..., P.CONTINUOUS] - mean) / std
            hide = x[..., P.I_PRESENT] == 0
            if d["mask_offscreen"]:
                hide |= x[..., P.I_VISIBLE] == 0
            x[hide] = 0.0
            video[lo:lo + 1000] = x.reshape(x.shape[0], x.shape[1], -1)
        s = dict(np.load(path / "samples.npz"))
        _CACHE[key] = (meta, video, s)
    meta, video, s = _CACHE[key]
    allowed_types = [Q.QTYPES.index(t) for t in d["question_types"]]
    rng = np.random.default_rng(12345)
    splits = {}
    for name in ["train", "val", "test"]:
        lo, hi = d[f"{name}_scenes"]
        scenes = np.arange(lo, hi)
        if d.get("subsample", 1.0) < 1.0:
            scenes = np.sort(rng.choice(scenes, max(1, int(len(scenes) * d["subsample"])), replace=False))
        sel = np.isin(s["scene"], scenes) & np.isin(s["qtype"], allowed_types)
        splits[name] = {k: v[sel] for k, v in s.items()}
        splits[name]["n_scenes"] = int(len(scenes))
    return {"meta": meta, "video": video, "splits": splits}


def make_tf_dataset(v, split: dict, batch: int, shuffle: bool, seed: int):
    """`v` is ONE tf.constant of the video array (float16) shared by all splits."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices(
        (split["scene"], split["q"], split["agroup"], split["y"]))
    if shuffle:
        ds = ds.shuffle(len(split["y"]), seed=seed, reshuffle_each_iteration=True)

    def _map(scene, q, grp, y):
        return (tf.cast(tf.gather(v, scene), tf.float32), tf.cast(q, tf.float32), grp), y

    return ds.batch(batch).map(_map, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
