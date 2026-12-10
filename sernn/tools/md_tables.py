import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import json, glob, statistics as st, numpy as np, torch
K = ["mean4", "descriptive_per_option", "explanatory_per_question", "predictive_per_question", "counterfactual_per_question"]
MODELS = [
 ("LSTM", "F1_E5_lstm"), ("일반 RNN (γ 0)", "F2_E5_rnn_g0"), ("seRNN 격자 (원 논문)", "F3_E5_sernn_grid_d3"),
 ("8곳 고정 · 1제곱", "E5_pairs"), ("8곳 고정 · 2제곱", "P2_E5_dist_squared"), ("8곳 고정 · 3제곱", "P3_E5_dist_pow3"),
 ("정사면체 + 노드 좌표 학습", "U1_E5_tetra_position"), ("노드 하나씩 옮기기 (2제곱)", "D3_single_node_migrate"), ("노드 하나씩 옮기기 (3제곱)", "D3_P3_single_node_migrate"),
 ("2제곱 + 군집 통합", "D1_merge_from30_min4"), ("이동만 (3제곱)", "U5_move_only"), ("합치기만 (3제곱)", "U6_merge_only"),
 ("최종: 3제곱 + 이동 + 합치기 (10 epoch)", "V0_D2_P3_merge_cap45_act_train"), ("최종, 5 epoch 주기", "U2_final_every5"), ("최종, 20 epoch 주기", "U3_final_every20"), ("최종, 30 epoch 주기", "U4_final_every30")]
recs = {}; allt = {}
for f, src in [(f, "T4") for f in glob.glob("results_ref/*.jsonl")] + [("results/ledger.jsonl", "local")]:
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r.get("status") != "ok" or "metrics" not in r: continue
        c = r["config"]; key = (c["name"], int(c["seed"]))
        g = (r.get("compute") or {}).get("gpu", "") or ""
        if "train_seconds_total" in (r.get("compute") or {}):
            allt.setdefault(c["name"], []).append(r["compute"]["train_seconds_total"] / 60)
        if key in recs and recs[key]["src"] == "T4" and src == "local": continue
        recs[key] = {"src": src, "t": [100 * r["metrics"]["test"][k] for k in K], "val": 100 * r["metrics"]["val"]["mean4"]}
print("| 모델 | 시드 | 4유형 평균 | 서술 | 설명 | 예측 | 반사실 | seed별 | 학습 시간(분, 평균) |\n|---|---|---|---|---|---|---|---|---|")
for lab, n in MODELS:
    rs = [(s, recs[(n, s)]) for s in (38, 40, 42) if (n, s) in recs]
    a = np.array([r["t"] for _, r in rs]); m = a.mean(0); sd = a[:, 0].std(ddof=1) if len(rs) > 1 else float("nan")
    tm = np.mean(allt.get(n, [np.nan]))
    print(f"| {lab} | {len(rs)} | {m[0]:.1f}" + (f" ± {sd:.1f}" if len(rs) > 1 else "") + " | " + " | ".join(f"{x:.1f}" for x in m[1:]) +
          " | " + " / ".join(f"{r['t'][0]:.1f}" for _, r in rs) + f" | {tm:.0f} |")
E = {}
for f in glob.glob("logs/cluster_eval*.json"): E.update(json.load(open(f, encoding="utf-8")))
CM = [("seRNN 격자", "F3_E5_sernn_grid_d3"), ("8곳 고정 · 2제곱", "P2_E5_dist_squared"), ("이동만", "U5_move_only"), ("합치기만", "U6_merge_only"), ("최종", "V0_D2_P3_merge_cap45_act_train")]
print("\n| 모델 | 분석 seed | 군집 수 | 군집 안 연결 (무작위) | 자기연결 | 안 쓰는 노드 | 모듈성 Q | 선택성 sel4 |\n|---|---|---|---|---|---|---|---|")
for lab, n in CM:
    v = sorted([x for x in E.values() if x["name"] == n], key=lambda x: x["seed"])
    print(f"| {lab} | {', '.join(str(x['seed']) for x in v)} | {' / '.join(str(len(x['clusters'])) for x in v)} | {100*np.mean([x['within'] for x in v]):.0f}% ({100*np.mean([x['within_chance'] for x in v]):.0f}%) | "
          f"{100*np.mean([x['self_share'] for x in v]):.1f}% | {np.mean([x['dead'] for x in v]):.1f} ({' / '.join(str(x['dead']) for x in v)}) | "
          f"{np.mean([x['Q'] for x in v if x['Q'] is not None]):.2f} | {np.mean([x['sel4'] for x in v]):.2f} |")
TK = ["개수", "존재", "색", "모양", "재질", "설명", "예측", "반사실"]
for lab, n in CM:
    print(f"\n#### {lab}\n")
    for x in sorted([x for x in E.values() if x["name"] == n], key=lambda x: x["seed"]):
        print(f"seed {x['seed']} (정확도 {100*x['mean4']:.1f}%, 군집 안 연결 {100*x['within']:.0f}%)\n")
        print("| 군집 크기 | 꺼진 노드 | " + " | ".join(TK) + " | 무작위 같은 크기 (개수·존재 / 속성 / 설명 / 예측·반사실) |\n|---|---|" + "---|" * 9)
        for c in sorted(x["clusters"], key=lambda c: -c["size"]):
            d = 100 * np.array(c["drop8"]); rg = 100 * np.array(c["rand_grp"])
            cells = " | ".join(f"{v:.0f}" for v in d) if d.max() >= 5 else " | ".join(["-"] * 8)
            print(f"| {c['size']} | {c['dead']} | {cells} | {' / '.join(f'{v:.0f}' for v in rg)} |")
        print()
# collapse
print("\n| 모델 | seed | 군집별 (크기: 모양) |\n|---|---|---|")
for lab, pat in [("이동만", "U5_move_only"), ("합치기만", "U6_merge_only"), ("최종 10", "V0_D2_P3"), ("최종 5", "U2_final"), ("최종 20", "U3_final"), ("최종 30", "U4_final"), ("정사면체 좌표 학습", "U1_E5_tetra")]:
    for f in sorted(glob.glob(f"results/weights/*{pat}*.pt")):
        sd = torch.load(f, map_location="cpu", weights_only=False); c = sd["core.coord"].numpy(); l = sd["core.lab_t"].numpy()
        out = []
        for k in sorted(set(l), key=lambda k: -(l == k).sum()):
            p = c[l == k]; s_ = p.std(0)
            out.append(f"{len(p)}: {'한 점' if s_.max() < 0.01 else ('평면' if s_.min() < 0.01 else '정상')}")
        print(f"| {lab} | {f.split('__')[2]} | {', '.join(out)} |")
