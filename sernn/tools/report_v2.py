"""Local side of v2 (runs on this PC while Colab trains): mirror Colab results from Google Drive (G:),
run the module analysis, add the 8-category analysis, and rewrite the auto table in 02_문서/04_실험상세_v2.md.

    python report_v2.py            once
    (auto_report_v2.sh calls it every 10 minutes)

8 categories = 5 descriptive subtypes (count, exist, color, shape, material) + explanatory, predictive,
counterfactual. Multiple-choice types are weakly learned, so modules may show up first between the
descriptive subtypes (plan §2.4). For each finished seRNN / LSTM run the test split is re-run on the CPU
with the saved weights (inference only) to get mean |activity| per category.
"""

from __future__ import annotations
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = _ROOT  # sernn/
sys.path.insert(0, str(HERE))
DRIVE = Path("G:/내 드라이브/딥러닝_1팀_CLEVRER/정적_모듈화_v2")
MIRROR = HERE / "results_mirror"
LOCAL_CACHE = (HERE / "../local/clevrer/cache_v2").resolve()
DOC = HERE.parent.parent / "02_문서" / "04_실험상세_v2.md"   # 12/03: merged into 02_문서 (2부 자동 결과표)
FEAT = (HERE / "../local/clevrer/features_v2").resolve()   # account-1 encoder output (precompute.py)
START, END = "<!-- AUTO:START -->", "<!-- AUTO:END -->"
CATS = ["count", "exist", "color", "shape", "material", "explanatory", "predictive", "counterfactual"]


def mirror() -> list[Path]:
    """Copy ledger, run JSONs, activity and weights of each account (only new or changed files)."""
    out = []
    for src in sorted(DRIVE.glob("results_*")) if DRIVE.exists() else []:
        dst = MIRROR / src.name
        for sub in ("", "runs", "activity", "weights", "figures"):
            s = src / sub if sub else src
            if not s.exists():
                continue
            d = dst / sub if sub else dst
            d.mkdir(parents=True, exist_ok=True)
            for f in s.iterdir():
                if f.is_file() and (not (d / f.name).exists() or f.stat().st_mtime > (d / f.name).stat().st_mtime):
                    try:
                        shutil.copy2(f, d / f.name)
                    except OSError:
                        pass                                   # file still being written / not synced
        out.append(dst)
    return out


def ledger(res: Path) -> list[dict]:
    f = res / "ledger.jsonl"
    rows = []
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass                                           # last line may be half-synced
    return rows


def category_analysis(res: Path):
    """mean |h| per category on the test split (CPU inference) -> <res>/category_metrics.jsonl"""
    import torch

    from model import Model
    from module_analysis import cohesion
    from train import Data

    out = res / "category_metrics.jsonl"
    done = {json.loads(l)["run_id"] for l in out.read_text(encoding="utf-8").splitlines() if l.strip()} if out.exists() else set()
    runs = [r for r in ledger(res) if r.get("status") == "ok" and r["config"]["train"].get("stage", 2) == 2
            and r["config"]["model"].get("core") in ("sernn", "lstm") and r["run_id"] not in done
            and (res / r["files"]["weights"]).exists()]
    if not runs:
        return
    torch.set_num_threads(4)
    data = None
    for r in runs:
        cfg = json.loads(json.dumps(r["config"]))
        cfg["paths"]["cache"] = str(LOCAL_CACHE)
        if (FEAT / "info.json").exists() and res.name in ("results_계정1", "results_local"):
            cfg["paths"]["features"] = str(FEAT)              # account-1 encoder output; account 2 trained its own encoder
        else:
            cfg["paths"]["features"] = None
        elif res.name == "results_local":
            continue
        if data is None:
            data = Data(cfg, torch.device("cpu"))
        if cfg["model"].get("units", 100) != 100:
            continue
        model = Model(cfg, data.meta, int(cfg["seed"]))
        model.load_state_dict(torch.load(res / r["files"]["weights"], map_location="cpu"), strict=False)  # old files lack coord buffers
        model.eval()
        tei = data.idx["test"]
        sums, cnt = np.zeros((8, 100)), np.zeros(8)
        with torch.no_grad():
            for i in range(0, len(tei), 2048):
                part = tei[i:i + 2048]
                slots, q, qt, ag, _, pre = data.batch(part)
                _, info = model(slots, q, qt, ag, pre)
                h = info["seq"].abs().mean(1).numpy()           # [B, 100] mean over steps
                sub = data.s["subtype"][part]
                qtn = qt.numpy()
                cat = np.where(qtn == 0, sub, qtn + 4)
                for c in range(8):
                    sel = cat == c
                    if sel.any():
                        sums[c] += h[sel].sum(0); cnt[c] += sel.sum()
        ma = sums / np.maximum(cnt, 1)[:, None]
        tot = ma.sum(0)
        alive = tot > 1e-6 * max(tot.max(), 1e-12)
        share = np.where(alive, ma / np.maximum(tot, 1e-12), 1 / 8)
        pref, spec = share.argmax(0), alive & (share.max(0) >= 0.25)   # uniform share = 0.125
        coords = model.core.coords if hasattr(model.core, "coords") else np.load(res / r["files"]["activity"])["coords"]
        coh, p = cohesion(coords, pref, spec, np.random.default_rng(0))
        row = {"run_id": r["run_id"], "name": cfg["name"], "seed": cfg["seed"], "n_active": int(alive.sum()),
               "n_specialised": int(spec.sum()), "n_pref": {CATS[c]: int(((pref == c) & spec).sum()) for c in range(8)},
               "cohesion": round(coh, 4), "cohesion_p": round(p, 4)}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("category", r["run_id"], row["n_specialised"], row["cohesion"], flush=True)


def table(results: list[Path]) -> str:
    lines = [START, "", f"## 8. 자동 결과표 (갱신 {time.strftime('%Y-%m-%d %H:%M')}) [측정, 시험 12500–14999]", "",
             "> 코랩 결과를 이 PC가 Drive(G:)에서 읽어 옮겨 적는다(`report_v2.py`). mean4 = 서술 문항 정확도 + 설명·예측·반사실 문제 단위 정확도의 평균. 해석은 본문에 따로 쓴다.", ""]
    for res in results:
        rows = [r for r in ledger(res) if r.get("status") == "ok"]
        mods = {}
        for fn in ("module_metrics.jsonl", "category_metrics.jsonl", "lesion.jsonl", "contrib.jsonl"):
            f = res / fn
            if f.exists():
                for l in f.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        x = json.loads(l); mods.setdefault(x["run_id"], {})[fn] = x
        lines += [f"### {res.name} ({len(rows)}회 완료)", "",
                  "| 조건 | seed | 최고 ep | mean4 | 서술 | 설명(문제) | 예측(문제) | 반사실(문제) | 활동 노드 | 응집도 4유형 (p) | 응집도 8범주 (p) | 절제 특이성 (무작위) | 군집 끄기 최대 하락 / 군집 특이성 | 동적 | 분 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|"]
        for r in rows:
            t, m = r["metrics"]["test"], mods.get(r["run_id"], {})
            mm, cm, le = m.get("module_metrics.jsonl", {}), m.get("category_metrics.jsonl", {}), m.get("lesion.jsonl", {})
            co = m.get("contrib.jsonl", {})
            dy = r.get("dynamics", {})
            dys = "—" if dy.get("method", "fixed") == "fixed" else f"{dy['method']} 교환 {dy.get('swaps_total')} 이동 {dy.get('mean_displacement')}"
            f = lambda v, nd=3: "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
            lines.append(
                f"| {r['config']['name']}{' (1단계)' if r['config']['train'].get('stage') == 1 else ''} | {r['config']['seed']} | "
                f"{r['metrics']['best_epoch']} | {f(t.get('mean4'))} | {f(t.get('descriptive_per_option'))} | "
                f"{f(t.get('explanatory_per_question'))} | {f(t.get('predictive_per_question'))} | {f(t.get('counterfactual_per_question'))} | "
                f"{mm.get('n_active_meanact', '—')} | {f(mm.get('cohesion_meanact'), 2)} ({f(mm.get('cohesion_meanact_p'), 2)}) | "
                f"{f(cm.get('cohesion'), 2)} ({f(cm.get('cohesion_p'), 2)}) | "
                f"{f(le.get('specificity_mean'))} ({f(le.get('specificity_random_mean'))}) | "
                f"{f(co.get('cluster_drop_max'))} / {f(co.get('cluster_specificity'), 2)} | {dys} | {round(r['seconds'] / 60)} |")
        lines.append("")
    lines.append(END)
    return "\n".join(lines)


def main():
    import subprocess
    results = mirror()
    acc2 = MIRROR / "results_계정2"                         # account 2: files pulled by Claude through the Drive connector
    if (acc2 / "ledger.jsonl").exists() and acc2 not in results:
        results.append(acc2)
    if (HERE / "results_local" / "ledger.jsonl").exists():
        results.append(HERE / "results_local")
    py = sys.executable
    for res in results:
        subprocess.run([py, str(HERE / "module_analysis.py"), "--results", str(res)], capture_output=True)
        if (FEAT / "info.json").exists() and res.name == "results_계정1":   # features = account-1 encoder only
            subprocess.run([py, str(HERE / "contrib.py"), "--results", str(res), "--features", str(FEAT),
                            "--cache", str(LOCAL_CACHE), "--only", "__s38__"], capture_output=True)
        try:
            category_analysis(res)
        except Exception as e:                                 # keep the report going
            print("category analysis failed:", repr(e)[:300], flush=True)
    if not results:
        print("no v2 results on Drive yet")
        return
    text = DOC.read_text(encoding="utf-8")
    block = table(results)
    if START in text:
        a, b = text.index(START), text.index(END) + len(END)
        text = text[:a] + block + text[b:]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    DOC.write_text(text, encoding="utf-8")
    print("report updated", [r.name for r in results])
    try:                                                       # 3D viewer (viewer/결과_시각화.html, viewer_data.json)
        import make_viewer
        make_viewer.main()
    except Exception as e:
        print("viewer failed:", repr(e)[:300])


if __name__ == "__main__":
    main()
