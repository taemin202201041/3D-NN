"""Perception front-end for the static-modularity study: NS-DR frame-parser detections -> slot tensor.

Source: official NS-DR video frame parser results (`derender_proposals.zip`, data.csail.mit.edu/clevrer).
Each video has, for every frame, Mask R-CNN detections with a COCO-RLE mask, colour/material/shape
and a confidence score. There are no object ids, no 3D positions and no collision labels.

What we build (1124 decision: no PropNet, no future module):
  * tracking   - CLEVRER objects in one video have unique (colour, material, shape) triples
                 (checked: 0 duplicates in annotations of videos 0-2999), so a detection joins the
                 track with the same triple. A detection whose triple is new but whose centroid is
                 within TRACK_DIST px of a track not seen in this frame is treated as an attribute
                 error and joins that track. Track attributes = majority vote over its detections.
  * slots      - up to 6 tracks, ordered by first appearance (then x).
  * features   - from the mask: image-plane centroid, finite-difference velocity, bbox size, area.
  * collisions - heuristic: the two masks start touching (gap <= CONTACT_PX in some column, not
                 touching in the previous frame). Mask contact also fires on occlusion, so this is
                 noisy; `check_collisions.py` measures it against the annotation collisions.

Feature layout per slot (F = 31):
    x y            centroid (x / 480, y / 320)
    vx vy          centroid velocity in px/frame ((f+1) - (f-1)) / 2
    bw bh area     bbox width/height (px / 100), mask area (px / 1000)
    present        detected in this frame (0/1)
    collide        contact onset inside this step's frame window (0/1)
    partner0..5    slot of the contact partner(s)
    cx cy          midpoint of the two centroids at onset (0 if none)
    color_* (8) material_* (2) shape_* (3)   track attributes (only when present)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

COLORS = ["gray", "red", "blue", "green", "brown", "cyan", "purple", "yellow"]
MATERIALS = ["rubber", "metal"]
SHAPES = ["cube", "sphere", "cylinder"]
SLOTS = 6
H, W = 320, 480
SCORE_MIN = 0.9     # NS-DR appendix B: proposals with confidence > .9
TRACK_DIST = 25.0   # px
CONTACT_PX = 2
VEL_CHANGE = 1.2    # px/frame, tuned on train videos 0-149 (see contacts)

FEATURES = (["x", "y", "vx", "vy", "bw", "bh", "area", "present", "collide"]
            + [f"partner{i}" for i in range(SLOTS)] + ["cx", "cy"]
            + [f"color_{c}" for c in COLORS] + [f"material_{m}" for m in MATERIALS]
            + [f"shape_{s}" for s in SHAPES])
F = len(FEATURES)  # 31
CONTINUOUS = [FEATURES.index(k) for k in ["x", "y", "vx", "vy", "bw", "bh", "area", "cx", "cy"]]
I_PRESENT = FEATURES.index("present")
I_VISIBLE = I_PRESENT
I_COLOR, I_MATERIAL, I_SHAPE = FEATURES.index("color_gray"), FEATURES.index("material_rubber"), FEATURES.index("shape_cube")


def sample_frames(frames: int, steps: int):
    """`steps` frames spread uniformly over the video. 1124 decision: 0, 5, 11, ..., 122, 127."""
    idx = np.round(np.linspace(0, frames - 1, steps)).astype(int)
    ends = list(idx[1:]) + [frames]
    return idx, list(zip(idx.tolist(), [int(e) for e in ends]))


# ---------------------------------------------------------------------- COCO RLE
def rle_counts(s: str) -> list[int]:
    """Decode a COCO compressed RLE string into run lengths (same algorithm as maskApi.c rleFrString)."""
    cnts: list[int] = []
    p, n = 0, len(s)
    while p < n:
        x, k, more = 0, 0, 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return cnts


def mask_columns(counts: list[int]):
    """Column-major runs -> per-column row interval (rmin, rmax) and moments. No full decode."""
    c = np.asarray(counts, np.int64)
    starts = np.concatenate([[0], np.cumsum(c)[:-1]])
    on_s, on_l = starts[1::2], c[1::2]
    keep = on_l > 0
    on_s, on_l = on_s[keep], on_l[keep]
    if len(on_s) == 0:
        return None
    col = on_s // H
    r0 = on_s % H
    r1 = np.minimum(r0 + on_l - 1, H - 1)  # runs crossing a column edge are clipped (objects touching the border)
    area = float(on_l.sum())
    cy = float((on_l * (r0 + r1) / 2.0).sum() / area)
    cx = float((on_l * col).sum() / area)
    rmin = np.full(W, 10**6, np.int64)
    rmax = np.full(W, -10**6, np.int64)
    np.minimum.at(rmin, col, r0)
    np.maximum.at(rmax, col, r1)
    return {"cx": cx, "cy": cy, "area": area, "x0": int(col.min()), "x1": int(col.max()),
            "y0": int(r0.min()), "y1": int(r1.max()), "rmin": rmin, "rmax": rmax}


def touching(a: dict, b: dict, px: int = CONTACT_PX) -> bool:
    if a["x0"] > b["x1"] + px or b["x0"] > a["x1"] + px or a["y0"] > b["y1"] + px or b["y0"] > a["y1"] + px:
        return False
    for sh in range(-px, px + 1):
        lo, hi = max(0, sh), W + min(0, sh)
        ar_min, ar_max = a["rmin"][lo:hi], a["rmax"][lo:hi]
        br_min, br_max = b["rmin"][lo - sh:hi - sh], b["rmax"][lo - sh:hi - sh]
        ok = (ar_max >= 0) & (br_max >= 0)
        if not ok.any():
            continue
        gap = np.maximum(ar_min[ok] - br_max[ok], br_min[ok] - ar_max[ok])
        if (gap <= px).any():
            return True
    return False


# ---------------------------------------------------------------------- per video
def parse_video(doc: dict, frames: int):
    """-> per-frame {track: stats}, track attributes (list of triples), slot order."""
    tracks: list[dict] = []   # {"votes": Counter-like dict, "first": frame, "last_xy": (x, y)}
    key_of: dict[tuple, int] = {}
    per_frame: list[dict[int, dict]] = [dict() for _ in range(frames)]
    by_index = {fr["frame_index"]: fr for fr in doc["frames"]}
    for f in range(frames):
        fr = by_index.get(f)
        if fr is None:
            continue
        dets = [o for o in fr["objects"] if o.get("score", 1.0) > SCORE_MIN]
        used: set[int] = set()
        pending = []
        for o in dets:
            st = mask_columns(rle_counts(o["mask"]["counts"]))
            if st is None:
                continue
            key = (o["color"], o["material"], o["shape"])
            k = key_of.get(key)
            if k is not None and k not in used:
                used.add(k)
                per_frame[f][k] = st
                tracks[k]["votes"][key] = tracks[k]["votes"].get(key, 0) + 1
                tracks[k]["xy"] = (st["cx"], st["cy"])
            else:
                pending.append((key, st))
        for key, st in pending:  # attribute errors: nearest unmatched track
            best, bd = None, TRACK_DIST
            for k, t in enumerate(tracks):
                if k in used:
                    continue
                d = np.hypot(t["xy"][0] - st["cx"], t["xy"][1] - st["cy"])
                if d < bd:
                    best, bd = k, d
            if best is None:
                best = len(tracks)
                tracks.append({"votes": {}, "first": f, "xy": (st["cx"], st["cy"])})
                key_of.setdefault(key, best)
            used.add(best)
            per_frame[f][best] = st
            tracks[best]["votes"][key] = tracks[best]["votes"].get(key, 0) + 1
            tracks[best]["xy"] = (st["cx"], st["cy"])
    attrs = [max(t["votes"].items(), key=lambda kv: kv[1])[0] for t in tracks]
    first_x = []
    for k, t in enumerate(tracks):
        first_x.append((t["first"], per_frame[t["first"]][k]["cx"] if k in per_frame[t["first"]] else 0.0))
    # keep the 6 most supported tracks (spurious tracks have few detections), then order by appearance
    support = sorted(range(len(tracks)), key=lambda k: -sum(tracks[k]["votes"].values()))[:SLOTS]
    order = sorted(support, key=lambda k: first_x[k])
    return per_frame, attrs, order


def _vel_change(per_frame, k, f, w=4):
    def pos(g):
        st = per_frame[g].get(k) if 0 <= g < len(per_frame) else None
        return None if st is None else np.array([st["cx"], st["cy"]])
    a, m, c = pos(f - w), pos(f), pos(f + w)
    if a is None or m is None or c is None:
        return 0.0
    return float(np.linalg.norm((c - m) - (m - a)) / w)


def contacts(per_frame: list[dict], order: list[int]):
    """Collision candidates: list of (frame, slot_a, slot_b, x, y).
    A contact onset counts only if either object's centroid velocity changes by >= VEL_CHANGE px/frame
    within the next 6 frames (occlusions touch in the image but do not change motion).
    Measured on train videos 0-149 against annotation collisions (+-6 frames): precision 0.69, recall 0.70."""
    out = []
    prev: set = set()
    for f, objs in enumerate(per_frame):
        now = set()
        present = [(s, k) for s, k in enumerate(order) if k in objs]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                (sa, ka), (sb, kb) = present[i], present[j]
                if touching(objs[ka], objs[kb]):
                    now.add((sa, sb))
                    if (sa, sb) not in prev:
                        a, b = objs[ka], objs[kb]
                        ch = max((max(_vel_change(per_frame, ka, g), _vel_change(per_frame, kb, g))
                                  for g in range(f, min(f + 7, len(per_frame)))), default=0.0)
                        if ch < VEL_CHANGE:
                            continue
                        out.append((f, sa, sb, (a["cx"] + b["cx"]) / 2, (a["cy"] + b["cy"]) / 2))
        prev = now
    return out


class DetectionPerception:
    name = "detection"

    def __init__(self, zip_path: str | Path, frames: int = 128, steps: int = 25, slots: int = SLOTS):
        self.zip_path = Path(zip_path)
        self.frames, self.steps, self.slots = frames, steps, slots
        self.idx, self.windows = sample_frames(frames, steps)
        self._z = None

    def _zip(self):
        if self._z is None:
            self._z = zipfile.ZipFile(self.zip_path)
            self._names = {Path(n).name: n for n in self._z.namelist()}
        return self._z

    def doc(self, scene: int) -> dict:
        z = self._zip()
        return json.loads(z.read(self._names[f"proposal_{scene:05d}.json"]))

    def perceive(self, scene: int, return_events: bool = False):
        self._zip()
        if f"proposal_{scene:05d}.json" not in self._names:   # missing video -> empty scene (counted in meta)
            out = np.zeros((self.steps, self.slots, F), np.float32)
            return (out, [], []) if return_events else out
        doc = self.doc(scene)
        per_frame, attrs, order = parse_video(doc, self.frames)
        ev = contacts(per_frame, order)
        out = np.zeros((self.steps, self.slots, F), np.float32)
        for t, (f0, f1) in enumerate(self.windows):
            for s, k in enumerate(order):
                st = per_frame[f0].get(k)
                if st is None:
                    continue
                row = out[t, s]
                row[0], row[1] = st["cx"] / W, st["cy"] / H
                a = per_frame[f0 - 1].get(k) if f0 > 0 else None
                b = per_frame[f0 + 1].get(k) if f0 + 1 < self.frames else None
                if a is not None and b is not None:
                    row[2], row[3] = (b["cx"] - a["cx"]) / 2, (b["cy"] - a["cy"]) / 2
                elif b is not None:
                    row[2], row[3] = b["cx"] - st["cx"], b["cy"] - st["cy"]
                elif a is not None:
                    row[2], row[3] = st["cx"] - a["cx"], st["cy"] - a["cy"]
                row[4], row[5] = (st["x1"] - st["x0"] + 1) / 100, (st["y1"] - st["y0"] + 1) / 100
                row[6] = st["area"] / 1000
                row[7] = 1.0
                c, m, sh = attrs[k]
                row[I_COLOR + COLORS.index(c)] = 1.0
                row[I_MATERIAL + MATERIALS.index(m)] = 1.0
                row[I_SHAPE + SHAPES.index(sh)] = 1.0
            for f, sa, sb, x, y in ev:
                if f0 <= f < f1:
                    for me, other in ((sa, sb), (sb, sa)):
                        out[t, me, 8] = 1.0
                        out[t, me, 9 + other] = 1.0
                        out[t, me, 15], out[t, me, 16] = x / W, y / H
        if return_events:
            return out, ev, [attrs[k] for k in order]
        return out


def make_perception(cfg: dict, clevrer_root: str | Path):
    d = cfg["data"]
    if d["perception"] != "detection":
        raise ValueError("정적_모듈화 uses NS-DR detections only (data.perception = 'detection')")
    zp = Path(clevrer_root) / cfg["paths"].get("detections", "derender/derender_proposals.zip")
    return DetectionPerception(zp, frames=d["frames"], steps=d["steps"], slots=d["slots"])
