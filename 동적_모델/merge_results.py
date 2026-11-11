"""Merge results produced elsewhere (e.g. Colab) into this folder's results/.

    python merge_results.py path/to/colab_results        # folder with runs/, ledger.jsonl, weights/
    python merge_results.py path/to/colab_results.zip

Ledger lines are appended only when (run_id, timestamp) is not already present; runs/*.json and
weights are copied without overwriting. RESULTS.md is rebuilt afterwards.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import results as R

HERE = Path(__file__).resolve().parent


def main(src: str):
    src = Path(src)
    tmp = None
    if src.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp())
        zipfile.ZipFile(src).extractall(tmp)
        src = tmp
    dst = HERE / json.loads((HERE / "config" / "base.json").read_text(encoding="utf-8"))["paths"]["results_dir"]
    (dst / "runs").mkdir(parents=True, exist_ok=True)
    have = set()
    if (dst / "ledger.jsonl").exists():
        for l in (dst / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l); have.add((r["run_id"], r.get("timestamp")))
    added = 0
    with open(dst / "ledger.jsonl", "a", encoding="utf-8") as f:
        for l in (src / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if (r["run_id"], r.get("timestamp")) in have:
                continue
            r["note"] = (r.get("note", "") + " [merged from external run]").strip()
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); added += 1
    for sub in ["runs", "weights"]:
        if (src / sub).exists():
            (dst / sub).mkdir(parents=True, exist_ok=True)
            for p in (src / sub).iterdir():
                if not (dst / sub / p.name).exists():
                    shutil.copy2(p, dst / sub / p.name)
    R.overview(dst)
    print(f"merged {added} ledger lines into {dst}")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1])
