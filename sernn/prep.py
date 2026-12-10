"""v2 data cache (03_sernn_v2_명세.md §2): NS-DR proposals -> slot table, natural-language questions.

    python prep.py            builds ../local/clevrer/cache_v2/ (once)

video.npy    float16 [15000, 38, 6, 26]   stream 0 (observed). Stream 1 (counterfactual) is built at
             batch time by zeroing the removed slot, so it is not stored.
samples.npz  per sample (descriptive question or one multiple-choice option):
             scene, q (48 word ids, left padded), y, qtype, subtype, agroup, qkey, choice, removed
meta.json    vocab, attribute word ids, x/y/vx/vy train statistics, counts

Slot table (teammate baseline spec 1.3, principle only):
  * detections with score > 0.9; object identity = (colour, material, shape); a triple must appear in
    more than 10 frames; ids in order of first appearance, at most 6
  * steps = frames 0, 5, ..., 125 (26 observed) + 12 empty steps = 38
  * position = mask centre (row mean, col mean) / 3.2; x = row, y = col; outside x in [-50, 150],
    y in [-50, 200] -> absent at that step
  * vx, vy = difference to the previous step when both steps are present, else 0
  * 26 features: x y vx vy present collide partner0-5 future colour8 material2 shape3
    (collide / partner / future are always 0: proposals have no collision or future information)
"""

from __future__ import annotations

import json
import os
import re
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import rle

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CLEVRER_ROOT", str((HERE / "../local/clevrer").resolve())))
OUT = ROOT / "cache_v2"
ZIP = ROOT / "derender" / "derender_proposals.zip"

COLORS = ["gray", "red", "blue", "green", "brown", "cyan", "purple", "yellow"]
MATERIALS = ["rubber", "metal"]
SHAPES = ["cube", "sphere", "cylinder"]
SLOTS, F, T_OBS, T = 6, 26, 26, 38
FRAMES = list(range(0, 126, 5))  # 26
N_SCENES = 15000
QTYPES = ["descriptive", "explanatory", "predictive", "counterfactual"]
SUBTYPES = ["count", "exist", "query_color", "query_shape", "query_material"]
CLASSES = ["yes", "no", "0", "1", "2", "3", "4", "5"] + SHAPES + COLORS + MATERIALS + ["correct", "wrong"]
SUB2GROUP = {"count": 0, "exist": 1, "query_color": 2, "query_shape": 3, "query_material": 4}
L = 48
_WORD = re.compile(r"[a-z]+|\d+")
_Z = None


def _zip():
    global _Z
    if _Z is None:
        _Z = zipfile.ZipFile(ZIP)
    return _Z


def video_table(scene: int) -> tuple[np.ndarray, list]:
    pdir = os.environ.get("PROPOSAL_DIR")   # local copy of the NS-DR processed proposals (same content, files named sim_XXXXX.json)
    doc = json.loads(Path(pdir, f"sim_{scene:05d}.json").read_text(encoding="utf-8")) if pdir else json.loads(_zip().read(f"proposal_{scene:05d}.json"))
    frames = {fr["frame_index"]: fr["objects"] for fr in doc["frames"]}
    count, first = {}, {}
    for f in sorted(frames):
        seen = set()
        for o in frames[f]:
            if o.get("score", 1.0) <= 0.9:
                continue
            k = (o["color"], o["material"], o["shape"])
            if k not in seen:
                seen.add(k)
                count[k] = count.get(k, 0) + 1
                first.setdefault(k, f)
    objs = sorted([k for k in count if count[k] > 10], key=lambda k: first[k])[:SLOTS]
    out = np.zeros((T, SLOTS, F), np.float32)
    prev = [None] * SLOTS
    for t, f in enumerate(FRAMES):
        best = {}
        for o in frames.get(f, []):
            k = (o["color"], o["material"], o["shape"])
            if o.get("score", 1.0) > 0.9 and k in objs and o["score"] > best.get(k, (0, None))[0]:
                best[k] = (o["score"], o)
        for s, k in enumerate(objs):
            if k not in best:
                prev[s] = None
                continue
            st = rle.mask_columns(rle.rle_counts(best[k][1]["mask"]["counts"]))
            if st is None:
                prev[s] = None
                continue
            x, y = st["cy"] / 3.2, st["cx"] / 3.2
            if not (-50 <= x <= 150 and -50 <= y <= 200):
                prev[s] = None
                continue
            row = out[t, s]
            row[0], row[1] = x, y
            if prev[s] is not None:
                row[2], row[3] = x - prev[s][0], y - prev[s][1]
            row[4] = 1.0
            row[13 + COLORS.index(k[0])] = 1.0
            row[21 + MATERIALS.index(k[1])] = 1.0
            row[23 + SHAPES.index(k[2])] = 1.0
            prev[s] = (x, y)
    return out, objs


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def removed_slot(question: str, objs: list) -> int:
    """'if the X is removed' / 'without the X' -> slot of the unique matching object, else -1."""
    t = question.lower()
    m = re.search(r"if the (.+?) is removed", t) or re.search(r"without the (.+?)[?,.]", t)
    if not m:
        return -1
    want = [w for w in words(m.group(1)) if w in COLORS + MATERIALS + SHAPES]
    hits = [s for s, k in enumerate(objs) if all(w in k for w in want)]
    return hits[0] if len(hits) == 1 else -1


def _work(scene):
    return scene, *video_table(scene)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    video = np.zeros((N_SCENES, T, SLOTS, F), np.float16)
    objs_of = {}
    with Pool(6) as pool:
        for i, (s, arr, objs) in enumerate(pool.imap_unordered(_work, range(N_SCENES), chunksize=25)):
            video[s] = arr
            objs_of[s] = objs
            if i % 1000 == 999:
                print(f"[prep] {i + 1}/{N_SCENES} videos ({time.time() - t0:.0f}s)", flush=True)
    qdir = ROOT / "raw"
    train_q = json.loads((qdir / "train.json").read_text(encoding="utf-8"))
    val_q = json.loads((qdir / "validation.json").read_text(encoding="utf-8"))
    vocab = sorted({w for v in train_q for q in v["questions"]
                    for w in words(q["question"]) + [x for c in q.get("choices", []) for x in words(c["choice"])]})
    tok = {w: i + 1 for i, w in enumerate(vocab)}       # 0 = pad
    sep = len(vocab) + 1                                  # last id = SEP
    cols = {k: [] for k in ["scene", "q", "y", "qtype", "subtype", "agroup", "qkey", "choice", "removed"]}
    unk = 0
    no_removed = 0

    def ids(text):
        nonlocal unk
        out = []
        for w in words(text):
            if w in tok:
                out.append(tok[w])
            else:
                unk += 1
        return out

    for v in train_q + val_q:
        s = v["scene_index"]
        for q in v["questions"]:
            ti = QTYPES.index(q["question_type"])
            head = ids(q["question"])
            qkey = s * 1000 + q["question_id"]
            rem = removed_slot(q["question"], objs_of[s]) if ti == 3 else -1
            if ti == 3 and rem < 0:
                no_removed += 1
            if ti == 0:
                rows = [(head, CLASSES.index(q["answer"]), SUBTYPES.index(q["question_subtype"]),
                         SUB2GROUP[q["question_subtype"]], -1)]
            else:
                rows = [(head + [sep] + ids(c["choice"]), CLASSES.index(c["answer"]), -1, 5, c["choice_id"])
                        for c in q["choices"]]
            for seq, y, sub, grp, ch in rows:
                seq = seq[-L:]
                arr = np.zeros(L, np.int16)
                arr[L - len(seq):] = seq                  # left padded (spec 1.4)
                for k, val in zip(cols, [s, arr, y, ti, sub, grp, qkey, ch, rem]):
                    cols[k].append(val)
    samples = {k: np.asarray(v) for k, v in cols.items()}
    samples["q"] = np.stack(cols["q"]).astype(np.int16)
    tr = video[:10000].astype(np.float32).reshape(-1, F)
    tr = tr[tr[:, 4] > 0]
    mean, std = tr[:, :4].mean(0), tr[:, :4].std(0) + 1e-6
    np.save(OUT / "video.npy", video)
    np.savez(OUT / "samples.npz", **samples)
    attr = [tok[w] for w in COLORS + MATERIALS + SHAPES]
    meta = {"vocab": vocab, "sep": sep, "n_tokens": sep + 1, "attr_word_ids": attr, "classes": CLASSES,
            "xyv_mean": mean.tolist(), "xyv_std": std.tolist(), "frames": FRAMES, "T": T, "slots": SLOTS, "F": F,
            "n_samples": int(len(samples["y"])), "unknown_words_in_val": unk,
            "counterfactual_without_removed_slot": no_removed,
            "objects_per_video_mean": float(np.mean([len(o) for o in objs_of.values()])),
            "seconds": round(time.time() - t0, 1)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("vocab",)}, indent=1))


if __name__ == "__main__":
    main()
