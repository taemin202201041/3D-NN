"""12/05 deck: one table over seeds 38/40/42 from the teammate ledgers (results_ref, Colab T4) + local runs (results/, RTX 4070 Ti,
3 runs at a time). Same settings; run ids differ only by the encoder path string in the config hash.

    python unify.py  -> logs/unified.json + printed table"""
import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import glob
import json
import statistics as st

MODELS = [  # label, (experiment, variant name)
    ("LSTM", "v2_32_e5_arch", "F1_E5_lstm"),
    ("일반 RNN (γ 0)", "v2_32_e5_arch", "F2_E5_rnn_g0"),
    ("seRNN 격자", "v2_32_e5_arch", "F3_E5_sernn_grid_d3"),
    ("정사면체 + 좌표 학습", "v2_37_unified", "U1_E5_tetra_position"),
    ("8곳 고정 거리 1제곱", "v2_24_obj_improve", "E5_pairs"),
    ("8곳 고정 거리 2제곱", "v2_26_e5_next", "P2_E5_dist_squared"),
    ("8곳 고정 거리 3제곱", "v2_27_e5_power", "P3_E5_dist_pow3"),
    ("2제곱 + 군집 통합", "v2_29_e5_cluster", "D1_merge_from30_min4"),
    ("최종: 3제곱 + 통합 (10 epoch마다)", "v2_33_act_train", "V0_D2_P3_merge_cap45_act_train"),
    ("최종, 5 epoch마다", "v2_37_unified", "U2_final_every5"),
    ("최종, 20 epoch마다", "v2_37_unified", "U3_final_every20"),
    ("최종, 30 epoch마다", "v2_37_unified", "U4_final_every30"),
]
SEEDS = (38, 40, 42)
K = ["mean4", "descriptive_per_option", "explanatory_per_question", "predictive_per_question", "counterfactual_per_question"]

recs = {}
for f, src in [(f, "T4") for f in glob.glob("results_ref/*.jsonl")] + [("results/ledger.jsonl", "local")]:
    try:
        lines = open(f, encoding="utf-8").read().splitlines()
    except FileNotFoundError:
        continue
    for l in lines:
        r = json.loads(l)
        if r.get("status") != "ok":
            continue
        c = r["config"]
        key = (r["experiment"], c["name"], int(c["seed"]))
        if key in recs and recs[key]["src"] == "T4" and src == "local":
            continue                                   # teammate's run first; local only fills gaps
        recs[key] = {"src": src, "test": {k: r["metrics"]["test"][k] for k in K}, "val": r["metrics"]["val"]["mean4"],
                     "min": round(r["compute"]["train_seconds_total"] / 60) if "compute" in r else None,
                     "gpu": r.get("compute", {}).get("gpu"), "params": r.get("compute", {}).get("params_core"),
                     "Q": r.get("structure", {}).get("Q"), "clusters": (r.get("dynamics") or {}).get("cluster_history", [{}])[-1].get("clusters")}

out = []
print(f"{'model':34s} {'n':>2s} {'mean4':>11s} {'서술':>5s} {'설명':>5s} {'예측':>5s} {'반사실':>5s}  T4분  seeds(src)")
for lab, e, n in MODELS:
    rs = [(s, recs[(e, n, s)]) for s in SEEDS if (e, n, s) in recs]
    if not rs:
        print(f"{lab:34s}  -"); continue
    m = {k: 100 * st.mean(r["test"][k] for _, r in rs) for k in K}
    sd = 100 * st.stdev([r["test"]["mean4"] for _, r in rs]) if len(rs) > 1 else 0.0
    t4 = [r["min"] for _, r in rs if r["gpu"] and "T4" in r["gpu"]]
    row = {"label": lab, "exp": e, "name": n, "n": len(rs), "mean": m, "sd4": sd, "T4_min": t4[0] if t4 else None,
           "per_seed": {s: {"mean4": 100 * r["test"]["mean4"], "src": r["src"], "min": r["min"], "Q": r["Q"], "clusters": r["clusters"]} for s, r in rs},
           "params": rs[0][1]["params"]}
    out.append(row)
    print(f"{lab:34s} {len(rs):2d} {m['mean4']:5.1f}±{sd:4.1f} " + " ".join(f"{m[k]:5.1f}" for k in K[1:])
          + f"  {row['T4_min'] or '-':>4}  " + ",".join(f"{s}{r['src'][0]}" for s, r in rs))
json.dump(out, open("logs/unified.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
