"""Perception front-end: one CLEVRER video -> object-slot tensor [T, SLOTS, F].

This is the ONLY place that knows where the scene information comes from. Everything after it
(dataset, model, training, scoring, JSON) only sees the tensor below, so swapping the annotation
reader for an image pipeline does not change the rest of the code.

    AnnotationPerception  reads the official CLEVRER annotation json (simulator ground truth).
                          We treat it as the output of a perfect image-refinement step.
    ImagePerception       placeholder for the real image pipeline (detector + tracker on the mp4).
                          It must return exactly the same array layout (FEATURES order, float32).

Feature layout per object slot (slot = object_id, max 6 objects in CLEVRER):
    x y z            position                      (continuous, standardised later)
    vx vy vz         velocity                      (continuous)
    ox oy oz         orientation                   (continuous)
    wx wy wz         angular velocity              (continuous)
    visible          inside_camera_view            (0/1)
    collide          collided between this sampled frame and the next one   (0/1)
    partner0..5      one-hot slot of the collision partner(s)   (0/1)
    cx cy cz         collision location (0 if no collision)     (continuous)
    present          object exists in this frame   (0/1)
    color_* (8) material_* (2) shape_* (3)          one-hot attributes
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COLORS = ["gray", "red", "blue", "green", "brown", "cyan", "purple", "yellow"]
MATERIALS = ["rubber", "metal"]
SHAPES = ["cube", "sphere", "cylinder"]
SLOTS = 6

FEATURES = (["x", "y", "z", "vx", "vy", "vz", "ox", "oy", "oz", "wx", "wy", "wz", "visible", "collide"]
            + [f"partner{i}" for i in range(SLOTS)] + ["cx", "cy", "cz", "present"]
            + [f"color_{c}" for c in COLORS] + [f"material_{m}" for m in MATERIALS]
            + [f"shape_{s}" for s in SHAPES])
F = len(FEATURES)  # 37
CONTINUOUS = [FEATURES.index(k) for k in
              ["x", "y", "z", "vx", "vy", "vz", "ox", "oy", "oz", "wx", "wy", "wz", "cx", "cy", "cz"]]
I_VISIBLE, I_PRESENT = FEATURES.index("visible"), FEATURES.index("present")


def sample_frames(frames: int, steps: int):
    """`steps` frames spread uniformly over the video (CLEVRER paper: 25 frames per video).
    Step t shows frame idx[t]; its collision window is [idx[t], idx[t+1]) (last one runs to the end)."""
    idx = np.round(np.linspace(0, frames - 1, steps)).astype(int)
    ends = list(idx[1:]) + [frames]
    return idx, list(zip(idx.tolist(), [int(e) for e in ends]))


class AnnotationPerception:
    """Ground-truth annotations as a stand-in for a refined image pipeline."""

    name = "annotation"

    def __init__(self, clevrer_root: str | Path, frames: int = 128, steps: int = 25, slots: int = SLOTS,
                 annotations_dir: str = "annotations"):
        self.ann_dir = Path(clevrer_root) / annotations_dir
        self.frames, self.steps, self.slots = frames, steps, slots
        self.idx, self.windows = sample_frames(frames, steps)

    def path(self, scene: int) -> Path:
        lo = scene // 1000 * 1000
        return self.ann_dir / f"annotation_{lo:05d}-{lo + 1000:05d}" / f"annotation_{scene:05d}.json"

    def perceive(self, scene: int) -> np.ndarray:
        ann = json.loads(self.path(scene).read_text(encoding="utf-8"))
        out = np.zeros((self.steps, self.slots, F), np.float32)
        props = {p["object_id"]: p for p in ann["object_property"]}
        hits: dict[int, list[tuple[int, int, list[float]]]] = {}
        for c in ann["collision"]:
            a, b = c["object_ids"]
            hits.setdefault(a, []).append((c["frame_id"], b, c["location"]))
            hits.setdefault(b, []).append((c["frame_id"], a, c["location"]))
        for t, (f0, f1) in enumerate(self.windows):
            for o in ann["motion_trajectory"][f0]["objects"]:
                k = o["object_id"]
                if k >= self.slots:
                    continue
                row = out[t, k]
                row[0:3], row[3:6] = o["location"], o["velocity"]
                row[6:9], row[9:12] = o["orientation"], o["angular_velocity"]
                row[12] = float(o["inside_camera_view"])
                for frame, partner, loc in hits.get(k, []):
                    if f0 <= frame < f1:
                        row[13] = 1.0
                        if partner < self.slots:
                            row[14 + partner] = 1.0
                        row[20:23] = loc
                row[23] = 1.0
                p = props[k]
                row[24 + COLORS.index(p["color"])] = 1.0
                row[32 + MATERIALS.index(p["material"])] = 1.0
                row[34 + SHAPES.index(p["shape"])] = 1.0
        return out


class ImagePerception:
    """TODO (image team): mp4 frames -> the same [T, SLOTS, F] array as AnnotationPerception.

    Expected steps: decode `video_{scene:05d}.mp4`, take the frames `sample_frames(frames, steps)` gives
    (25 frames spread uniformly over the 128-frame video), detect objects
    (mask + colour/material/shape), keep a consistent slot id per object across frames (tracking),
    estimate position/velocity in the same table coordinates, detect collisions inside each frame
    window, and fill FEATURES in the same order. Nothing else in the pipeline needs to change.
    """

    name = "image"

    def __init__(self, clevrer_root, frames=128, steps=25, slots=SLOTS, encoder=None):
        self.video_dir = Path(clevrer_root) / "videos"
        self.frames, self.steps, self.slots, self.encoder = frames, steps, slots, encoder
        self.idx, self.windows = sample_frames(frames, steps)

    def perceive(self, scene: int) -> np.ndarray:
        raise NotImplementedError("Image refinement is not connected yet; use data.perception='annotation'.")


def make_perception(cfg: dict, clevrer_root: str | Path):
    d = cfg["data"]
    cls = {"annotation": AnnotationPerception, "image": ImagePerception}[d["perception"]]
    kw = {"annotations_dir": cfg["paths"].get("annotations_dir", "annotations")} if d["perception"] == "annotation" else {}
    return cls(clevrer_root, frames=d["frames"], steps=d["steps"], slots=d["slots"], **kw)
