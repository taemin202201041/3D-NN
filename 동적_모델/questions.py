"""Question / answer encoding.

Question input: bag of program tokens.
    [question program token counts (V)] + [choice program token counts (V)] + [question type one-hot (4)]
The official test split (15000-19999) has no programs, so we use the official validation split as test.

Answer output: 23 classes. Multiple-choice questions become one sample per choice (correct/wrong).
Answer groups say which classes are possible for a sample (used by model.answer_mask):
    0 count -> 0..5 | 1 exist -> yes/no | 2 color | 3 shape | 4 material | 5 choice -> correct/wrong
"""

from __future__ import annotations

import numpy as np

from perception import COLORS, MATERIALS, SHAPES

QTYPES = ["descriptive", "explanatory", "predictive", "counterfactual"]
SUBTYPES = ["count", "exist", "query_color", "query_shape", "query_material"]
CLASSES = ["yes", "no", "0", "1", "2", "3", "4", "5"] + SHAPES + COLORS + MATERIALS + ["correct", "wrong"]
N_CLASSES = len(CLASSES)  # 23
GROUPS = ["count", "exist", "color", "shape", "material", "choice"]
_GROUP_CLASSES = {
    "count": ["0", "1", "2", "3", "4", "5"],
    "exist": ["yes", "no"],
    "color": COLORS,
    "shape": SHAPES,
    "material": MATERIALS,
    "choice": ["correct", "wrong"],
}
ALLOWED = np.zeros((len(GROUPS), N_CLASSES), np.float32)
for _g, _names in _GROUP_CLASSES.items():
    for _n in _names:
        ALLOWED[GROUPS.index(_g), CLASSES.index(_n)] = 1.0
_SUB2GROUP = {"count": 0, "exist": 1, "query_color": 2, "query_shape": 3, "query_material": 4}


def build_vocab(question_files: list[list[dict]]) -> list[str]:
    vocab = set()
    for videos in question_files:
        for v in videos:
            for q in v["questions"]:
                vocab.update(q["program"])
                for c in q.get("choices", []):
                    vocab.update(c["program"])
    return sorted(vocab)


def encode_videos(videos: list[dict], vocab: list[str]) -> dict[str, np.ndarray]:
    """All samples of the given question-file entries as flat arrays."""
    tok = {t: i for i, t in enumerate(vocab)}
    v_n = len(vocab)
    cols = {k: [] for k in ["scene", "q", "y", "qtype", "subtype", "agroup", "qkey", "choice"]}
    for v in videos:
        s = v["scene_index"]
        for q in v["questions"]:
            base = np.zeros(2 * v_n + len(QTYPES), np.uint8)
            for t in q["program"]:
                base[tok[t]] += 1
            ti = QTYPES.index(q["question_type"])
            base[2 * v_n + ti] = 1
            qkey = s * 1000 + q["question_id"]
            if ti == 0:
                rows = [(base, CLASSES.index(q["answer"]), SUBTYPES.index(q["question_subtype"]),
                         _SUB2GROUP[q["question_subtype"]], -1)]
            else:
                rows = []
                for c in q["choices"]:
                    b = base.copy()
                    for t in c["program"]:
                        b[v_n + tok[t]] += 1
                    rows.append((b, CLASSES.index(c["answer"]), -1, 5, c["choice_id"]))
            for b, y, sub, grp, ch in rows:
                cols["scene"].append(s); cols["q"].append(b); cols["y"].append(y)
                cols["qtype"].append(ti); cols["subtype"].append(sub); cols["agroup"].append(grp)
                cols["qkey"].append(qkey); cols["choice"].append(ch)
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["q"] = np.stack(cols["q"]).astype(np.uint8)
    for k in ["scene", "y", "qtype", "subtype", "agroup", "choice"]:
        out[k] = out[k].astype(np.int32)
    out["qkey"] = out["qkey"].astype(np.int64)
    return out
