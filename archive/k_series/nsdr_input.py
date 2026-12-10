"""seRNN input built from the NS-DR stage I + II outputs (data.perception = "nsdr").

Stage I  (video frame parser, Mask R-CNN)  -> data/clevrer_nsdr/processed_proposals   (released for all 20000 videos)
Stage II (dynamics predictor, PropNet)      -> per video: objects + predictions[what_if] = trajectory (every 5 frames, 0..185) + collisions
    videos 10000-19999: released predictions   data/clevrer_nsdr/propnet_preds/<data.nsdr_official>/sim_XXXXX.json
    videos 0-9999:      our PropNet (trained as in the paper)   data/clevrer_nsdr/<data.nsdr_ours>/sim_XXXXX.json

One row of the video table = [T=38 steps, 2 streams x 6 slots x F] :
    stream 0 = what_if -1 (the observed part, frames 0-125, plus the predicted future, frames 130-185)
    stream 1 = the counterfactual rollout with the object named in the question removed (zeros for the other questions)
Rows 0..14999 = video id with stream 1 empty; extra rows = (video, removed object) pairs that a counterfactual question asks about,
the sample field "row" points to the row a question reads (dataset.batches uses it when present).
Per slot (slot = object id, max 6): x y vx vy (standardised) present collide partner0..5 future color(8) material(2) shape(3)
The removed object is read from the question TEXT ("if the X is removed" / "without the X"), matched to the object attributes.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

import questions as Q
from perception import COLORS, MATERIALS, SHAPES

SLOTS, T, STEP = 6, 38, 5
FEAT = ["x", "y", "vx", "vy", "present", "collide"] + [f"partner{i}" for i in range(SLOTS)] + ["future"] \
       + [f"color_{c}" for c in COLORS] + [f"material_{m}" for m in MATERIALS] + [f"shape_{s}" for s in SHAPES]
F = len(FEAT)                       # 26
CONT = [0, 1, 2, 3]
N_SCENES = 15000
_RM = re.compile(r"(?:if the (.+?) (?:is|are|were|was) removed|without the (.+?)(?:,|\?| which| what| will|$))", re.I)


def proposals_as_preds(path: Path) -> dict:
    """opt-in data.nsdr_source = "proposals": the NS-DR stage I output ONLY (no PropNet), in the same format as a prediction file.
    Objects = (color, material, shape) identities detected (score > 0.9) in more than 10 frames (the filter of the paper's PropNet),
    ids by first appearance; position = mask centre (row, col) every 5 frames of the observed video; no collisions, no future;
    what_if r = the same observed trajectory without object r (NOT a simulation)."""
    from pycocotools import mask as M
    import collections
    d = json.loads(path.read_text(encoding="utf-8"))
    cnt = collections.Counter((o["color"], o["material"], o["shape"]) for fr in d["frames"] for o in fr["objects"] if float(o["score"]) > 0.9)
    first = {}
    for fi, fr in enumerate(d["frames"]):
        for o in fr["objects"]:
            k = (o["color"], o["material"], o["shape"])
            if float(o["score"]) > 0.9 and cnt[k] > 10 and k not in first:
                first[k] = fi
    keys = sorted(first, key=lambda k: first[k])[:SLOTS]
    objects = [{"color": k[0], "material": k[1], "shape": k[2], "id": i} for i, k in enumerate(keys)]
    traj = []
    for fi in range(0, len(d["frames"]), STEP):
        objs = []
        for o in d["frames"][fi]["objects"]:
            k = (o["color"], o["material"], o["shape"])
            if float(o["score"]) <= 0.9 or k not in keys:
                continue
            mk = o["mask"]
            m = M.decode({"size": mk["size"], "counts": mk["counts"].encode()})
            ys, xs = np.nonzero(m)
            if len(ys):
                objs.append({"x": float(ys.mean()) / 3.2, "y": float(xs.mean()) / 3.2, "color": k[0], "material": k[1], "shape": k[2]})   # /3.2: PropNet's 100 x 150 frame scale
        traj.append({"frame_index": fi, "objects": objs})
    preds = [{"what_if": -1, "trajectory": traj, "collisions": []}]
    for o in objects:
        k = (o["color"], o["material"], o["shape"])
        preds.append({"what_if": o["id"], "collisions": [],
                      "trajectory": [{"frame_index": t["frame_index"], "objects": [x for x in t["objects"] if (x["color"], x["material"], x["shape"]) != k]} for t in traj]})
    return {"objects": objects, "predictions": preds}


def pred_path(here: Path, cfg: dict, scene: int) -> Path:
    d = cfg["data"]
    root = (here / cfg["paths"].get("nsdr_dir", "data/clevrer_nsdr")).resolve()
    if d.get("nsdr_source", "propnet") == "proposals":
        return root / "processed_proposals" / f"sim_{scene:05d}.json"
    if scene >= 10000:
        return root / "propnet_preds" / d.get("nsdr_official", "with_edge_supervision_old") / f"sim_{scene:05d}.json"
    return root / d.get("nsdr_ours", "our_preds") / f"sim_{scene:05d}.json"


def _key(o):
    return (o["color"], o["material"], o["shape"])


def stream(pred: dict, ids: dict) -> np.ndarray:
    """one prediction (trajectory + collisions) -> [T, SLOTS, F] raw (continuous not standardised)"""
    x = np.zeros((T, SLOTS, F), np.float32)
    for fr in pred["trajectory"]:
        k = fr["frame_index"] // STEP
        if k >= T:
            continue
        x[k, :, FEAT.index("future")] = float(fr["frame_index"] >= 128)
        for o in fr["objects"]:
            i = ids.get(_key(o))
            if i is None or i >= SLOTS or not (-50.0 <= o["x"] <= 150.0 and -50.0 <= o["y"] <= 200.0):   # the released rollouts have NaN and exploded positions (about 5%): treated as absent (frame is 100 x 150)
                continue
            x[k, i, 0], x[k, i, 1], x[k, i, 4] = o["x"], o["y"], 1.0
    pres = x[..., 4] > 0
    both = pres[1:] & pres[:-1]
    x[1:, :, 2:4] = np.where(both[..., None], x[1:, :, 0:2] - x[:-1, :, 0:2], 0.0)
    for c in pred.get("collisions", []):
        k = c["frame"] // STEP
        if k >= T:
            continue
        a = [ids.get(_key(o)) for o in c["objects"]]
        if None in a or max(a) >= SLOTS:
            continue
        i, j = a[0], a[1]
        x[k, i, 5] = x[k, j, 5] = 1.0
        x[k, i, 6 + j] = x[k, j, 6 + i] = 1.0
    return x


def attrs_block(objects: list, x: np.ndarray):
    o0 = FEAT.index("color_" + COLORS[0])
    for o in objects:
        i = o["id"]
        if i >= SLOTS:
            continue
        x[:, i, o0 + COLORS.index(o["color"])] = 1.0
        x[:, i, o0 + 8 + MATERIALS.index(o["material"])] = 1.0
        x[:, i, o0 + 10 + SHAPES.index(o["shape"])] = 1.0
        x[:, i, :][x[:, i, 4] == 0] = 0.0                   # absent at a step: whole slot zero


def removed_object(question: str, objects: list):
    m = _RM.search(question)
    if not m:
        return None
    desc = set(Q.words(m.group(1) or m.group(2)))
    cand = [o for o in objects if all(w not in desc for w in COLORS + MATERIALS + SHAPES if w not in (o["color"], o["material"], o["shape"]))]
    return cand[0]["id"] if len(cand) == 1 else (cand[0]["id"] if cand else None)


def program_ids(here: Path, cfg: dict, allq: list, seq_len: int):
    """token ids of the parsed question program (+ SEP + parsed choice program), in the sample order of questions.encode_videos_seq"""
    pdir = (here / cfg["paths"].get("nsdr_dir", "data/clevrer_nsdr")).resolve() / "clevrer_official" / "executor" / "data" / "parsed_programs"
    oe, mc = {}, {}
    for f in ("oe_1000pg_train_new.json", "oe_1000pg_val_new.json"):
        for v in json.loads((pdir / f).read_text(encoding="utf-8")).values():
            for q in v["questions"]:
                oe[(v["scene_index"], q["question"])] = q["program"]
    for f in ("mc_1000q_4000c_train_new.json", "mc_1000q_4000c_val_new.json"):
        for v in json.loads((pdir / f).read_text(encoding="utf-8")).values():
            for q in v["questions"]:
                mc[(v["scene_index"], q["question"])] = (q["question_program"], [c["program"] for c in q["choices"]])
    train_tok = set()
    for (s, _), p in oe.items():
        if s < 10000:
            train_tok.update(p)
    for (s, _), (p, cs) in mc.items():
        if s < 10000:
            train_tok.update(p)
            for c in cs:
                train_tok.update(c)
    vocab = sorted(train_tok)
    tok = {t: i + 1 for i, t in enumerate(vocab)}
    sep = len(vocab) + 1

    def pad(r):
        r = r[-seq_len:]
        return [0] * (seq_len - len(r)) + r
    out, miss = [], 0
    for v in allq:
        s = v["scene_index"]
        for q in v["questions"]:
            if q["question_type"] == "descriptive":
                p = oe.get((s, q["question"]))
                miss += p is None
                out.append(pad([tok[t] for t in (p or []) if t in tok]))
            else:
                p = mc.get((s, q["question"]))
                miss += p is None
                qp, cps = p if p else ([], [])
                for j, _ in enumerate(q["choices"]):
                    cp = cps[j] if j < len(cps) else []
                    out.append(pad([tok[t] for t in qp if t in tok] + [sep] + [tok[t] for t in cp if t in tok]))
    return np.asarray(out, np.int16), vocab, miss


def build_nsdr_cache(cfg: dict, here: Path, out: Path) -> Path:
    paths = cfg["paths"]
    qdir = (here / paths.get("official_questions_dir", "../data_large_v1/data_large_v1/cache")).resolve()
    train_q = json.loads((qdir / "official_questions_train.json").read_text(encoding="utf-8"))
    val_q = json.loads((qdir / "official_questions_validation.json").read_text(encoding="utf-8"))
    allq = train_q + val_q
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    preds, missing = {}, []
    for s in range(N_SCENES):
        p = pred_path(here, cfg, s)
        ok = p.exists()
        if ok and s < 10000 and cfg["data"].get("nsdr_source", "propnet") != "proposals":   # our own predictions: skip a file that a stopped run left half written
            try:
                json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                ok = False
        if ok:
            preds[s] = p
        else:
            missing.append(s)
    # which (video, removed object) rows are needed
    cf_rows, objs_of = {}, {}

    src = cfg["data"].get("nsdr_source", "propnet")

    def load(s):
        return proposals_as_preds(preds[s]) if src == "proposals" else json.loads(preds[s].read_text(encoding="utf-8"))

    q_rm = {}                                                   # (scene, question_id) -> removed object id or None
    n_cf, n_ok = 0, 0
    for v in allq:
        s = v["scene_index"]
        if s not in preds:
            continue
        cfq = [q for q in v["questions"] if q["question_type"] == "counterfactual"]
        if not cfq:
            continue
        d = load(s)
        for q in cfq:
            n_cf += 1
            r = removed_object(q["question"], d["objects"])
            q_rm[(s, q["question_id"])] = r
            if r is not None and any(p["what_if"] == r for p in d["predictions"]):
                n_ok += 1
                cf_rows.setdefault((s, r), N_SCENES + len(cf_rows))
    n_rows = N_SCENES + len(cf_rows)
    video = np.lib.format.open_memmap(out / "video_raw.npy", mode="w+", dtype=np.float16, shape=(n_rows, T, 2 * SLOTS * F))
    need_cf = {}
    for (s, r), row in cf_rows.items():
        need_cf.setdefault(s, []).append((r, row))
    for k, s in enumerate(preds):
        d = load(s)
        ids = {_key(o): o["id"] for o in d["objects"]}
        by_w = {p["what_if"]: p for p in d["predictions"]}
        base = stream(by_w[-1], ids)
        attrs_block(d["objects"], base)
        video[s, :, : SLOTS * F] = base.reshape(T, -1)
        for r, row in need_cf.get(s, []):
            cf = stream(by_w[r], ids)
            attrs_block(d["objects"], cf)
            video[row, :, : SLOTS * F] = base.reshape(T, -1)
            video[row, :, SLOTS * F:] = cf.reshape(T, -1)
        if k % 2000 == 1999:
            print(f"[nsdr] {k + 1}/{len(preds)} videos ({time.time() - t0:.0f}s)", flush=True)
    # standardise x y vx vy with present objects of the fit rows (train scenes that have predictions)
    lo, hi = cfg["data"]["train_scenes"]
    fit = [s for s in range(lo, hi) if s in preds] or [s for s in preds][:2000]
    a = np.asarray(video[fit], np.float32).reshape(len(fit), T, 2, SLOTS, F)[:, :, 0]
    a = a[a[..., 4] > 0]
    mu, sd = a[:, CONT].mean(0), a[:, CONT].std(0) + 1e-6
    for lo_ in range(0, n_rows, 2000):
        x = np.asarray(video[lo_:lo_ + 2000], np.float32).reshape(-1, T, 2, SLOTS, F)
        pres = x[..., 4:5] > 0
        x[..., CONT] = np.where(pres, (x[..., CONT] - mu) / sd, 0.0)
        video[lo_:lo_ + 2000] = x.reshape(x.shape[0], T, -1).astype(np.float16)
    video.flush()
    # questions: word ids (word_seq) + the row each sample reads
    vocab = Q.build_vocab([train_q])
    seq_len = int(cfg["data"].get("seq_len", 48))
    row_of = {i: i for i in range(N_SCENES)}
    samples = Q.encode_videos_seq(allq, vocab, row_of, seq_len)
    rows = []
    for v in allq:
        s = v["scene_index"]
        for q in v["questions"]:
            r = q_rm.get((s, q["question_id"])) if q["question_type"] == "counterfactual" else None
            row = cf_rows.get((s, r), s)
            rows += [row] * (1 if q["question_type"] == "descriptive" else len(q["choices"]))
    samples["row"] = np.asarray(rows, np.int32)
    assert len(samples["row"]) == len(samples["y"])
    qmode = cfg["data"].get("nsdr_question", "text")
    n_unparsed = 0
    if qmode == "program":                       # NS-DR stage III output: programs from the paper's question parser (trained on 1000 programs), released for every split
        samples["q"], vocab, n_unparsed = program_ids(here, cfg, allq, seq_len)
        rng = np.random.default_rng(0)
        table = rng.normal(0, 1, (len(vocab) + 2, 300)).astype(np.float32) / np.sqrt(300)   # fixed random token vectors (program tokens have no word2vec)
        table[0] = 0.0
    else:
        paper = (here / paths.get("paper_dir", "data/clevrer_paper")).resolve()
        ws = json.loads((paper / "w2v_words.json").read_text(encoding="utf-8"))
        vec = np.load(paper / "w2v.npy")
        look = {w: vec[i] for i, w in enumerate(ws)}
        table = np.zeros((len(vocab) + 2, vec.shape[1]), np.float32)
        for i, w in enumerate(vocab):
            if w in look:
                table[i + 1] = look[w]
    np.savez(out / "samples.npz", **samples)
    D = 2 * SLOTS * F
    meta = {"annotation": False, "nsdr": True, "vocab": vocab, "classes": Q.CLASSES, "groups": Q.GROUPS, "qtypes": Q.QTYPES, "subtypes": Q.SUBTYPES,
            "scenes": list(range(N_SCENES)), "feat_mean": [0.0] * D, "feat_std": [1.0] * D, "steps": T, "feat_dim": D,
            "perception": "nsdr", "nsdr_source": src, "features": FEAT, "cont_mean": mu.tolist(), "cont_std": sd.tolist(),
            "missing_predictions": len(missing), "missing_first_last": [missing[0], missing[-1]] if missing else None,
            "question_input": qmode, "unparsed_questions": n_unparsed, "counterfactual_questions": n_cf, "counterfactual_resolved": n_ok, "cf_rows": len(cf_rows),
            "attr_word_ids": [(vocab.index(w) + 1 if w in vocab else 0) for w in COLORS + MATERIALS + SHAPES],
            "emb": table.tolist(), "seq_len": seq_len, "n_samples": int(len(samples["y"])), "built_seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[nsdr] cache done: {len(preds)} videos with predictions, {len(missing)} missing, counterfactual questions resolved {n_ok}/{n_cf}, "
          f"{len(cf_rows)} counterfactual rows ({time.time() - t0:.0f}s)", flush=True)
    return out
