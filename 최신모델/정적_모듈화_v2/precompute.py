"""Run a frozen stage-1 encoder once over every sample and store its output, so stage 2 trains only the core
(fast enough on this PC's CPU). Same numbers as running the encoder inside the model (no noise is applied in
the encoder; the 0.05 input noise is added after it, in Model.forward).

    python precompute.py --encoder <encoders/xxx.pt> [--out ../../local/clevrer/features_v2]
-> video128.npy float16 [N, 26, 128] (observed steps; steps 26-37 have no video, so the encoder gives 0 there), qv600.npy float16 [N, 600], info.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import Encoder
from train import Data, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", default="../../local/clevrer/features_v2")
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()
    out = resolve(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((resolve("config/base.json")).read_text(encoding="utf-8"))
    cfg["train"]["stage"] = 1                                   # Data without features
    torch.set_num_threads(6)
    data = Data(cfg, torch.device("cpu"))
    enc = Encoder(data.meta["n_tokens"], data.meta["attr_word_ids"], data.meta["sep"])
    enc.load_state_dict(torch.load(a.encoder, map_location="cpu"))
    enc.eval()
    n = len(data.s["y"])
    v = np.lib.format.open_memmap(out / "video128.npy", mode="w+", dtype=np.float16, shape=(n, 26, 128))
    q = np.lib.format.open_memmap(out / "qv600.npy", mode="w+", dtype=np.float16, shape=(n, 600))
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, n, a.bs):
            ix = np.arange(i, min(i + a.bs, n))
            slots, qq, *_ = data.batch(ix)
            x, qv = enc(slots, qq)
            assert float(x[:, 26:, :128].abs().max()) == 0.0
            v[ix] = x[:, :26, :128].numpy().astype(np.float16)
            q[ix] = qv.numpy().astype(np.float16)
            if (i // a.bs) % 50 == 0:
                print(f"{i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    v.flush(); q.flush()
    (out / "info.json").write_text(json.dumps({"encoder": str(Path(a.encoder).name), "n": n,
                                               "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    print("done", out, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
