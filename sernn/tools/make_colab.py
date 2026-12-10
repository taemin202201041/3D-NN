"""Build the two Colab notebooks for v2 (each account runs its own share of the plan).

    python make_colab.py            -> 2차 노트북 colab_계정1_v2_2차.ipynb, colab_계정2_v2_2차.ipynb
    python make_colab.py --round1   -> 1차 노트북도 다시 만든다

Each notebook embeds every .py file and the experiment configs, downloads CLEVRER questions and the NS-DR
proposals from the official site, builds the cache (or copies it from Drive), and runs the queue seed by
seed, one fresh process per run. Results go to Google Drive, so a cut session resumes (finished run_ids
are skipped). Account 2 reuses account 1's stage-1 encoder through a shared Drive folder.
"""

from __future__ import annotations

import os as _os, sys as _sys; from pathlib import Path as _P  # run from sernn/ so imports and relative paths work
_H = _P(__file__).resolve().parent; _ROOT = _H.parent if _H.name in ('analysis', 'viz', 'tools') else _H; _sys.path[:0] = [str(_ROOT), str(_ROOT / 'viz')]; _os.chdir(_ROOT)
import json
from pathlib import Path

HERE = _ROOT  # sernn/
CODE = ["prep.py", "rle.py", "model.py", "train.py", "analysis/lesion.py", "module_analysis.py", "viz/plot_modules.py", "contrib.py",
        "analysis/node_need.py"]
DRIVE = "/content/drive/MyDrive/딥러닝_1팀_CLEVRER/정적_모듈화_v2"
URLS = {"raw/train.json": "https://data.csail.mit.edu/clevrer/questions/train.json",
        "raw/validation.json": "https://data.csail.mit.edu/clevrer/questions/validation.json",
        "derender/derender_proposals.zip": "https://data.csail.mit.edu/clevrer/derender_proposals.zip"}
PLANS = {
    "계정1": {"exps": ["v2_00_stage1.json", "v2_01_baseline.json", "v2_02_static.json"], "seeds": [38, 40, 42],
              "desc": "1단계 입력부 학습 → 팀원 모델 재현(LSTM·RNN·격자·정사면체) → 우리 정적 모듈화 S1–S4. 45회 + 1단계"},
    "계정2": {"exps": ["v2_09_acct2_controls.json", "v2_05_dynamic.json", "v2_03_k4_static.json", "v2_04_new.json"], "seeds": [38, 40],
              "desc": "동적 좌표(좌표 학습·벡터 스왑·역할 스왑·배선 비용 스왑) → 팀원 k4 정적 방법(A–D) → 새 요인(γ·활성화·leak·손실 가중). 44회. 계정1의 1단계 입력부를 공유받아 쓴다"},
}
# 11/30 2차: 단일 노드 이동(계정1, 같은 입력부의 로컬 결과와 비교) / 로컬 대기열을 GPU로 + seed 반복(계정2)
PLANS2 = {
    "계정1": {"exps": ["v2_00_stage1.json", "v2_12_migrate_full.json"], "seeds": [38, 40, 42],
              "desc": "2차(11/30): 8군집 단일 노드 이동 — 고정·크기 고정 재배치·이동+미세조정·이동+고정·전체 이동·좌표 학습만. 18회(1회 약 1시간)"},
    "계정2": {"exps": ["v2_13_acct2_modules.json"], "seeds": [38, 40, 42],
              "desc": "2차(11/30): 정사면체 고정·중요도 재배치·무작위 재배치 대조, 8군집 과제 신호 입력·군집 문, lr 2e-3·3e-3. 24회. 계정1의 1단계 입력부를 공유받아 쓴다"},
}

# 12/02 3차: 물체별 입력(H1) 정적·동적 비교를 두 계정에서 동시에. 영상 15,000개 전부, 120 epoch, 프레임 고정, 공간 벌점 γ 0.03 유지
ENC_POOL = "v2_00_stage1__pool__s38__0b1b5f00"            # 계정1 1단계(기존 입력)
ENC_BOTH = "v2_19c_slot_encoder__pool_both__s38__e015ebbe"  # 계정1이 3차에서 학습하는 1단계(물체별 입력)
PLANS3 = {
    "계정1": {"exps": ["v2_00_stage1.json", "v2_19c_slot_encoder.json", "v2_20_slot_static_dynamic.json"], "seeds": [38],
              "desc": "3차(12/02) 계정1: ① 1단계 인코더를 물체별 입력(영상 128 + 슬롯별 64×12 = 896)으로 다시 학습 → ② 정적: 8곳 배치 고정 + 물체별 입력. 기존 입력 결과(v2_12 k8_fixed 0.712)는 이 폴더에 있다. 2회, 약 2–2.5시간",
              "steps": ["run('config/v2_19c_slot_encoder.json')",
                        "run('config/v2_20_slot_static_dynamic.json', only='k8_fixed_both')"]},
    "계정2": {"exps": ["v2_20_slot_static_dynamic.json"], "seeds": [38],
              "desc": "3차(12/02) 계정2: 동적(정사면체 + 좌표 학습) ① 기존 입력(계정1 1단계 인코더) → ② 물체별 입력(계정1이 3차에서 학습하는 인코더, 생길 때까지 5분마다 기다림). 2회, 약 2–2.5시간. 계정1 폴더 공유(바로가기) 필요",
              "steps": [f"run('config/v2_20_slot_static_dynamic.json', only='tetra_position_pool', enc=find_enc('{ENC_POOL}'))",
                        f"run('config/v2_20_slot_static_dynamic.json', only='tetra_position_both', enc=find_enc('{ENC_BOTH}', wait=True))"]},
}
import base64 as _b64
NL = chr(10)
ENC_EMBED = ("import base64, os" + NL + "os.makedirs('/content/v2/enc', exist_ok=True)" + NL + "".join(
    f"open('/content/v2/enc/{f.stem}.pt', 'wb').write(base64.b64decode({_b64.b64encode(f.read_bytes()).decode()!r}))" + NL
    for f in sorted((HERE / "enc_shared").glob("*.pt"))) + "print('embedded encoders:', sorted(os.listdir('/content/v2/enc')))" + NL)
STEP_CODE = """import subprocess, time, os
env = dict(os.environ, PYTHONUTF8='1')
ROOTS = ['/content/drive/MyDrive/딥러닝_1팀_CLEVRER/정적_모듈화_v2', '/content/drive/MyDrive/정적_모듈화_v2']

def find_enc(name, wait=False):
    # 계정1 폴더의 1단계 인코더를 이름으로 정확히 찾는다(입력 방식이 다른 인코더를 잘못 쓰지 않게)
    if os.path.exists(f'/content/v2/enc/{name}.pt'):          # 노트북에 들어 있는 인코더(공유 폴더 없이도 됨)
        print('encoder (embedded):', name, flush=True); return f'/content/v2/enc/{name}.pt'
    while True:
        hits = [f'{r}/results_계정1/encoders/{name}.pt' for r in ROOTS if os.path.exists(f'{r}/results_계정1/encoders/{name}.pt')]
        if hits:
            time.sleep(60)                                   # 저장이 끝날 시간
            print('encoder:', hits[0], flush=True); return hits[0]
        if not wait:
            raise FileNotFoundError(name + ' — 계정1 폴더를 공유받아 바로가기를 추가했는지 확인')
        print(time.strftime('%H:%M'), '계정1 인코더 기다리는 중:', name, flush=True); time.sleep(300)

def run(exp, seed=38, only=None, enc=None):
    extra = (['--only', only] if only else []) + (['--set', f'train.encoder="{enc}"'] if enc else [])
    fails = 0
    while True:
        dry = subprocess.run(['python', 'train.py', '--exp', exp, '--seeds', str(seed), '--dry-run'] + extra,
                             cwd='/content/v2', env=env, capture_output=True, text=True).stdout
        todo = [l for l in dry.splitlines() if l.startswith('run ')]
        if not todo:
            return
        print(time.strftime('%H:%M'), '시작/이어 하기:', todo[0][4:].strip(), flush=True)
        t0 = time.time()
        p = subprocess.run(['python', 'train.py', '--exp', exp, '--seeds', str(seed), '--max-runs', '1'] + extra,
                           cwd='/content/v2', env=env, capture_output=True, text=True)
        lines = (p.stdout + p.stderr).strip().splitlines()
        keep = [l for l in lines if 'resumed' in l or 'compute:' in l or 'done in' in l]
        print('\\n'.join(keep[-3:] or lines[-3:]), f'({(time.time() - t0) / 60:.0f}분)', flush=True)
        if p.returncode != 0:
            fails += 1
            print('\\n'.join(lines[-15:]))
            if fails >= 2:                                   # 12/03: one automatic retry from the checkpoint
                print('FAILED 2번 — 위 오류를 알려 주세요. 다음 실험으로 넘어갑니다'); return
            print('FAILED — 중간 저장에서 한 번 더 이어 갑니다', flush=True)

"""

def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


def build(acct: str, plan: dict | None = None, tag: str = ""):
    plan = plan or PLANS[acct]
    files = {Path(n).name: (HERE / n).read_text(encoding="utf-8") for n in CODE}
    base = json.loads((HERE / "config/base.json").read_text(encoding="utf-8"))
    base["paths"] = {"cache": "/content/clevrer/cache_v2", "results_dir": f"{DRIVE}/results_{acct}"}
    files["config/base.json"] = json.dumps(base, indent=2, ensure_ascii=False)
    for e in plan["exps"]:
        files[f"config/{e}"] = (HERE / "config" / e).read_text(encoding="utf-8")
    cells = [md(f"""# 정적 좌표 모듈화 v2 — {acct}

**할 일:** {plan['desc']}

- 모델: `02_문서/02_모델_명세.md`(팀원 베이스라인 원리 + 우리 정적 모듈화 요인). 실험 계획: `02_문서/04_실험상세_v2.md`
- **런타임 → 런타임 유형 변경 → GPU(T4 이상)** 후 위에서부터 차례로 실행한다.
- 결과는 Drive `{DRIVE}/results_{acct}/`에 쌓인다. 세션이 끊기면 처음부터 다시 실행하면 된다(끝난 실행은 건너뜀).
""" + ("""
**계정2 준비:** 계정1이 `딥러닝_1팀_CLEVRER/정적_모듈화_v2` 폴더를 계정2와 공유하고, 계정2는 그 폴더를 **내 드라이브에 바로가기 추가**한다.
그러면 계정1의 1단계 입력부(`results_계정1/encoders/*.pt`)를 그대로 쓴다. 입력부가 없으면 계정2가 직접 1단계를 학습한다.
이 경우 계정 간 결과 비교에 입력부 차이가 섞이니 기록해 둔다.
""" if acct == "계정2" else "")),
             code("!nvidia-smi -L\nfrom google.colab import drive\ndrive.mount('/content/drive')"),
             code("import os, json, pathlib\nW = pathlib.Path('/content/v2'); (W / 'config').mkdir(parents=True, exist_ok=True)\n"
                  f"FILES = {json.dumps(files, ensure_ascii=False)}\n"
                  "for k, v in FILES.items():\n    (W / k).write_text(v, encoding='utf-8')\nprint(sorted(FILES))"),
             md("## 데이터 (CC0, 공식 사이트) — 캐시가 Drive에 있으면 복사만 한다"),
             code(f"""import os, shutil, subprocess, pathlib
R = pathlib.Path('/content/clevrer'); C = R / 'cache_v2'; D = pathlib.Path('{DRIVE}/cache_v2')
if (D / 'meta.json').exists():
    shutil.copytree(D, C, dirs_exist_ok=True); print('cache copied from Drive')
else:
    urls = {json.dumps(URLS)}
    for rel, url in urls.items():
        p = R / rel; p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            subprocess.run(['wget', '-q', '-c', '-O', str(p), url], check=True)
    env = dict(os.environ, CLEVRER_ROOT=str(R), PYTHONUTF8='1')
    subprocess.run(['python', 'prep.py'], cwd='/content/v2', env=env, check=True)
    shutil.copytree(C, D, dirs_exist_ok=True); print('cache built and saved to Drive')
print(json.load(open(C / 'meta.json'))['n_samples'], 'samples')"""),
             ]
    if acct == "계정2":
        cells.append(md("## 1단계 입력부: 계정1 것을 공유받아 쓴다"))
        cells.append(code("""import glob
SHARED = sorted(glob.glob('/content/drive/MyDrive/정적_모듈화_v2/results_계정1/encoders/*.pt') +
                glob.glob('/content/drive/MyDrive/딥러닝_1팀_CLEVRER/정적_모듈화_v2/results_계정1/encoders/*.pt'))
ENCODER = SHARED[-1] if SHARED else None
print('shared encoder:', ENCODER or '없음 → 이 계정에서 1단계를 학습한다')"""))
    exps = [f"config/{e}" for e in plan["exps"]]
    seeds = plan["seeds"]
    stage1 = "if ENCODER is None:\n    run_exp('config/v2_00_stage1.json', 38)\n" if acct == "계정2" else ""
    extra_set = "['--set', f'train.encoder=\"{ENCODER}\"'] if ENCODER and 'stage1' not in exp else []" if acct == "계정2" else "[]"
    if acct == "계정2":
        cells[2]["source"] = cells[2]["source"].replace("FILES = ", "FILES = ", 1)
        files_stage1 = (HERE / "config" / "v2_00_stage1.json").read_text(encoding="utf-8")
        cells[2]["source"] += f"\n(W / 'config/v2_00_stage1.json').write_text({json.dumps(files_stage1, ensure_ascii=False)}, encoding='utf-8')"
    cells.append(md("## 실험 대기열 (seed 순서: 한 seed의 모든 조건 → 다음 seed). 실행마다 새 프로세스"))
    cells.append(code(f"""import subprocess, time, os
env = dict(os.environ, PYTHONUTF8='1')
{"ENCODER = None" if acct == "계정1" else ""}
def run_exp(exp, seed):
    extra = {extra_set}
    while True:
        dry = subprocess.run(['python', 'train.py', '--exp', exp, '--seeds', str(seed), '--dry-run'] + extra,
                             cwd='/content/v2', env=env, capture_output=True, text=True).stdout
        if not any(l.startswith('run ') for l in dry.splitlines()):
            return
        t0 = time.time()
        p = subprocess.run(['python', 'train.py', '--exp', exp, '--seeds', str(seed), '--max-runs', '1'] + extra,
                           cwd='/content/v2', env=env, capture_output=True, text=True)
        lines = (p.stdout + p.stderr).strip().splitlines()
        print('\\n'.join(lines[-3:]), f'({{(time.time() - t0) / 60:.0f}}분)', flush=True)
        if p.returncode != 0:
            print('FAILED — 위 오류를 확인한다'); return

{stage1}{"run_exp('config/v2_00_stage1.json', 38)" + chr(10) if acct == "계정1" else ""}for seed in {seeds}:
    for exp in {[e for e in exps if 'stage1' not in e]}:
        run_exp(exp, seed)
print('ALL DONE')"""))
    cells.append(md("## 분석: 모듈 지표 · 그림 · 절제 (끝난 실행만)"))
    cells.append(code(f"""import subprocess, os
env = dict(os.environ, PYTHONUTF8='1'); RES = '{DRIVE}/results_{acct}'
for cmd in (['python', 'module_analysis.py', '--results', RES], ['python', 'plot_modules.py', '--results', RES],
            ['python', 'lesion.py', '--results', RES]):
    p = subprocess.run(cmd, cwd='/content/v2', env=env, capture_output=True, text=True)
    print(cmd[1], (p.stdout + p.stderr)[-1500:])"""))
    cells.append(md("## 결과 요약 (시험 12500–14999, 주 지표 mean4 = 서술 문항 + 객관식 문제 단위 3개의 평균)"))
    cells.append(code(f"""import json, pandas as pd
rows = [json.loads(l) for l in open('{DRIVE}/results_{acct}/ledger.jsonl', encoding='utf-8') if l.strip()]
df = pd.DataFrame([{{'run': r['config']['name'], 'seed': r['config']['seed'], 'stage': r['config']['train']['stage'],
                    'best_ep': r['metrics']['best_epoch'], **{{k: r['metrics']['test'].get(k) for k in
                    ['mean4', 'descriptive_per_option', 'explanatory_per_question', 'predictive_per_question',
                     'counterfactual_per_question']}}, 'min': round(r['seconds'] / 60)}} for r in rows])
pd.set_option('display.width', 200); print(df.to_string(index=False))
print(df.groupby('run')['mean4'].agg(['mean', 'std', 'count']).sort_values('mean', ascending=False))"""))
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                        "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    out = HERE / f"colab_{acct}_v2{tag}.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)
    return out


if __name__ == "__main__":
    import sys
    if "--round1" in sys.argv:
        for a in PLANS:
            build(a)
    if "--round2" in sys.argv:
        for a in PLANS2:
            build(a, PLANS2[a], "_2차")
    PLANS4 = {   # 12/02 4차 (3차가 끝난 뒤 실행): B1 군집 통합·분리, B2 + 학습 중 죽은 노드 되살리기
        "계정1": {"exps": ["v2_22_cluster_merge.json"], "seeds": [38],
                  "desc": "4차(12/02) 계정1: B1 — 8곳 배치에서 시작해 군집을 통째로 움직인다. 과제가 겹치는 군집은 당겨 합치고, 겹치지 않는 군집은 떨어뜨린다. 기존 입력(계정1 1단계 인코더). 영상 전부, 120 epoch, γ 0.03. 1회 약 1–1.5시간. 3차가 끝난 뒤 실행",
                  "steps": [f"run('config/v2_22_cluster_merge.json', enc=find_enc('{ENC_POOL}'))"]},
        "계정2": {"exps": ["v2_23_cluster_merge_revive.json"], "seeds": [38],
                  "desc": "4차(12/02) 계정2: B2 — B1 + 학습 중 죽은 노드 되살리기(epoch 10–90, 10마다). 노드마다 다른 방법 9가지. 기존 입력(계정1 1단계 인코더). 영상 전부, 120 epoch, γ 0.03. 1회 약 1–1.5시간. 3차가 끝난 뒤 실행",
                  "steps": [f"run('config/v2_23_cluster_merge_revive.json', enc=find_enc('{ENC_POOL}'))"]},
    }
    PLANS5 = {   # 12/02 5차: 물체별 입력 개선안 E1–E5 (계정1, 유료)
        "계정1": {"exps": ["v2_24_obj_improve.json"], "seeds": [38],
                  "desc": "5차(12/02) 계정1: 물체별 입력 개선안 E1–E5. 기존 1단계 인코더를 고정해 재사용하고 슬롯별 출력으로 만든 추가 입력을 붙인다(추가 입력 가중치는 0에서 시작 → 시작 시점은 기존 모델과 같음). E1 12칸 이어 붙이기, E2 원래 영상 6칸 + 지운 물체 + 두 스트림 차이, E3 질문 기반 어텐션 4헤드, E4 질문 관련도 순 정렬, E5 E1 + 물체 쌍(충돌) 특징. 8곳 배치 고정, 영상 전부, 120 epoch, γ 0.03. 5회, 약 5–6시간. 비교: 0.712",
                  "steps": [f"run('config/v2_24_obj_improve.json', only='{v}', enc=find_enc('{ENC_POOL}'))"
                            for v in ("E1_concat_safe", "E2_stream0_removed", "E3_attention4", "E4_sorted_by_question", "E5_pairs")]},
    }
    PLANS6 = {   # 12/02 6차: 팀원 아이디어 T1–T4 (계정2)
        "계정2": {"exps": ["v2_25_teammate_ideas.json"], "seeds": [38],
                  "desc": "6차(12/02) 계정2: 팀원 기록에서 가져온 아이디어 T1–T4. T1 거리 제곱 공간 벌점, T2 거리 제곱 + 군집 통합·분리, T3 군집 사이 벌점 ×3 + 역할 스왑, T4 함께 활성화되는 노드끼리 당기는 좌표 학습. 8곳 배치 시작, 기존 1단계 인코더(노트북에 들어 있음), 영상 전부, 120 epoch, γ 0.03. 4회, 약 4–5시간. 비교: 8곳 배치 고정 0.712, B1 0.715",
                  "steps": [f"run('config/v2_25_teammate_ideas.json', only='{v}', enc=find_enc('{ENC_POOL}'))"
                            for v in ("T1_dist_squared", "T2_dist_squared_cluster_merge", "T3_intercluster3_role_swap", "T4_coactivation_attract")]},
    }
    E = "v2_00_stage1__pool__s38__0b1b5f00"
    PLANS9 = {   # 12/02 9차: 전체 실험 리스트를 계정 2개로 (모두 E5)
        "계정1": {"exps": ["v2_27_e5_power.json", "v2_28_e5_self.json"], "seeds": [38],
                  "desc": "9차(12/02) 계정1: 모두 E5(물체별 입력 + 물체 쌍). ① 거리 거듭제곱 P1.5·P3·PB(군집 사이만 제곱) ② 자기연결 S1(자기연결에도 벌점)·S2(노드별 leak 학습)·S1+S2 (②는 거리 제곱 위). 8곳 배치, 기존 1단계 인코더(노트북에 들어 있음), 영상 전부, 프레임 고정, 120 epoch, γ 0.03. 6회, 약 9시간",
                  "steps": [f"run('config/v2_27_e5_power.json', only='{v}', enc=find_enc('{E}'))" for v in ("P15_E5_dist_pow1_5", "P3_E5_dist_pow3", "PB_E5_between_squared")]
                           + [f"run('config/v2_28_e5_self.json', only='{v}', enc=find_enc('{E}'))" for v in ("S1_self_nearest", "S2_leak_learn", "S1S2_self_nearest_leak_learn")]},
        "계정2": {"exps": ["v2_26_e5_next.json", "v2_24_obj_improve.json", "v2_29_e5_cluster.json"], "seeds": [38],
                  "desc": "9차(12/02) 계정2: 모두 E5(물체별 입력 + 물체 쌍). ① W1 손실 4유형 25% 가중·P2 거리 제곱·E5 seed 40 ② 연관 과제 군집 D1(통합 epoch 30부터, 4개에서 멈춤)·D2(겹침 0.6 이상·크기 35 이하만 통합)·D3(단일 노드 이동)·D4(꺼진 노드 되살리기 + 10 epoch 벌점 면제) (②는 거리 제곱 위). 8곳 배치에서 시작, 기존 1단계 인코더(노트북에 들어 있음), 영상 전부, 프레임 고정, 120 epoch, γ 0.03. 7회, 약 10시간",
                  "steps": [f"run('config/v2_26_e5_next.json', only='{v}', enc=find_enc('{E}'))" for v in ("W1_E5_equal_types", "P2_E5_dist_squared")]
                           + [f"run('config/v2_24_obj_improve.json', seed=40, only='E5_pairs', enc=find_enc('{E}'))"]
                           + [f"run('config/v2_29_e5_cluster.json', only='{v}', enc=find_enc('{E}'))" for v in ("D1_merge_from30_min4", "D2_merge_overlap_sizecap", "D3_single_node_migrate", "D4_revive_grace")]},
    }
    R = lambda cfg, v, seed=38: (f"run('config/{cfg}', only='{v}', enc=find_enc('{E}'))" if seed == 38 else
                                 f"run('config/{cfg}', seed={seed}, only='{v}', enc=find_enc('{E}'))")
    PLANS11_V0 = {  # 12/05 11차 0단계: 학습 중 노드 활동을 학습 데이터로 (D2 3제곱 상한 45, seed 38)
        "계정1": {"exps": ["v2_33_act_train.json"], "seeds": [38],
                  "desc": "11차 0단계(12/05) 계정1: V0 — 기존 최고 모델(D2 3제곱 + 조건부 군집 통합, 상한 45, seed 38)과 모든 설정이 같고, 학습 중 군집 겹침 계산에 쓰는 노드 활동만 검증 데이터 대신 학습 데이터로 읽는다. 기존 결과(시험 0.847, 검증 0.848, 군집 4개, 특이성 0.386)와 같으면 이후 seed 38 실험은 다시 하지 않는다. 1회, 약 1.5–2시간(T4). 끊기면 다시 '모두 실행'",
                  "steps": [R("v2_33_act_train.json", "V0_D2_P3_merge_cap45_act_train")]},
    }
    PLANS11_B = {  # 12/05 11차 계정2: 0단계(V0)와 상관없는 실험 — 학습 중 노드 활동을 읽지 않는다
        "계정2": {"exps": ["v2_24_obj_improve.json", "v2_32_e5_arch.json", "v2_35_lstm_param_matched.json"],
                  "seeds": [38],
                  "desc": "11차(12/05) 계정2: 0단계와 상관없는 실험 8회. ① E5 seed 42 ② 일반 RNN γ 0 seed 40·42 ③ LSTM seed 40·42 ④ 파라미터를 맞춘 LSTM(은닉 26, 코어 171,808) seed 38·40·42 모두 E5, 기존 1단계 인코더(노트북에 들어 있음), 영상 전부, 프레임 0,5,…,125, 120 epoch. 정확도와 함께 파라미터·학습·추론 시간·GPU 메모리를 기록. 약 9–10시간(T4). 끊기면 다시 '모두 실행'",
                  "steps": [R("v2_24_obj_improve.json", "E5_pairs", 42),
                            R("v2_32_e5_arch.json", "F2_E5_rnn_g0", 40), R("v2_32_e5_arch.json", "F2_E5_rnn_g0", 42),
                            R("v2_32_e5_arch.json", "F1_E5_lstm", 40), R("v2_32_e5_arch.json", "F1_E5_lstm", 42)]
                           + [R("v2_35_lstm_param_matched.json", "F4_E5_lstm_h26", sd) for sd in (38, 40, 42)]},
        # 12/05: R5 moved to account 1 after V0 — its source layout came from a run that read validation activity
    }
    PLANS11_S1 = {  # 12/05 11차 1단계(계정1): V0 차이 없음(검증 0.850 vs 0.848, 군집 4 = 4) → seed 38 재실행 없이 진행
        "계정1": {"exps": ["v2_33_act_train.json", "v2_36_stage1_act_train.json", "v2_34_learned_layout.json"], "seeds": [38],
                  "desc": "11차 1단계(12/05) 계정1: 14회, 모두 학습 중 노드 활동을 학습 데이터로 읽는다(V0에서 기존과 차이 없음 확인). ① D2 3제곱 상한 45 seed 40·42 ② 상한 35 seed 40·42 ③ D3 3제곱 seed 40·42 ④ R1 D1 3제곱 최소 군집 6개 seed 38 ⑤ R4 평면 8곳(2D) seed 38·40·42 ⑥ R5 V0의 학습된 배치로 처음부터 seed 38·40·42 ⑦ R2 상한 45 + leak 학습 seed 38(맨 뒤: 검증 NMI 재확인 뒤 뺄 수 있음). 모두 E5, 기존 1단계 인코더(노트북에 들어 있음), 영상 전부, 프레임 0,5,…,125, 120 epoch, γ 0.03. 약 20시간(T4). 끊기면 다시 '모두 실행'",
                  "steps": [R("v2_33_act_train.json", "V0_D2_P3_merge_cap45_act_train", sd) for sd in (40, 42)]
                           + [R("v2_36_stage1_act_train.json", "D2_P3_merge_cap35_act_train", sd) for sd in (40, 42)]
                           + [R("v2_36_stage1_act_train.json", "D3_P3_single_node_migrate_act_train", sd) for sd in (40, 42)]
                           + [R("v2_36_stage1_act_train.json", "R1_D1_P3_merge_min6", 38)]
                           + [R("v2_36_stage1_act_train.json", "R4_D2_P3_merge_cap45_2d", sd) for sd in (38, 40, 42)]
                           + [R("v2_34_learned_layout.json", "R5_learned_layout_P3", sd) for sd in (38, 40, 42)]
                           + [R("v2_36_stage1_act_train.json", "R2_D2_P3_merge_cap45_leak_learn", 38)]},
    }
    if "--stage1" in sys.argv:
        for a in PLANS11_S1:
            out = build(a, PLANS11_S1[a], "_11차_1단계")
            nb = json.loads(out.read_text(encoding="utf-8"))
            for c in nb["cells"]:
                if "def run_exp" in "".join(c["source"]):
                    c["source"] = ENC_EMBED + STEP_CODE + chr(10).join(PLANS11_S1[a]["steps"]) + chr(10) + "print('ALL DONE')"
            nb["cells"] = [c for c in nb["cells"] if "'lesion.py', '--results'" not in "".join(c["source"])
                           and "## 분석: 모듈 지표" not in "".join(c["source"])]
            out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.exit(0)
    if "--acct2" in sys.argv:
        for a in PLANS11_B:
            out = build(a, PLANS11_B[a], "_11차_비교_배치")
            nb = json.loads(out.read_text(encoding="utf-8"))
            for c in nb["cells"]:
                if "def run_exp" in "".join(c["source"]):
                    c["source"] = ENC_EMBED + STEP_CODE + chr(10).join(PLANS11_B[a]["steps"]) + chr(10) + "print('ALL DONE')"
            nb["cells"] = [c for c in nb["cells"] if "'lesion.py', '--results'" not in "".join(c["source"])
                           and "## 분석: 모듈 지표" not in "".join(c["source"])]
            out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.exit(0)
    if "--v0" in sys.argv:
        for a in PLANS11_V0:
            out = build(a, PLANS11_V0[a], "_11차_0단계_V0")
            nb = json.loads(out.read_text(encoding="utf-8"))
            for c in nb["cells"]:
                if "def run_exp" in "".join(c["source"]):
                    c["source"] = ENC_EMBED + STEP_CODE + chr(10).join(PLANS11_V0[a]["steps"]) + chr(10) + "print('ALL DONE')"
            nb["cells"] = [c for c in nb["cells"] if "'lesion.py', '--results'" not in "".join(c["source"])
                           and "## 분석: 모듈 지표" not in "".join(c["source"])]   # 분석 칸만 뺀다(코드 칸은 유지)
            nb["cells"].append(code("""# V0 판정: 기존 실행(검증 데이터로 활동 계산)과 비교
import json
r = [json.loads(l) for l in open('""" + DRIVE + """/results_계정1/ledger.jsonl', encoding='utf-8') if 'V0_D2_P3' in l][-1]
m = r['metrics']; te, va = m['test'], m['val']
print('V0 시험 mean4', round(te['mean4'], 4), '(기존 0.847) / 검증 mean4', round(va['mean4'], 4), '(기존 0.848)')
print('best epoch', m['best_epoch'], '/ 돈 epoch', m['epochs_run'], '(군집 수·특이성은 가중치로 로컬에서 분석)')
print('판정: 검증 차이', round(va['mean4'] - 0.848, 4), '→', '차이 없음' if abs(va['mean4'] - 0.848) <= 0.005 else '차이 있음(보고)')"""))
            out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        sys.exit(0)
    PLANS10 = {  # 12/03 10차: 미세조정·통신성·다른 모델 비교·seed 반복 (모두 E5, γ 0.03)
        "계정1": {"exps": ["v2_28_e5_self.json", "v2_27_e5_power.json", "v2_30_e5_tune.json", "v2_31_e5_comm.json", "v2_32_e5_arch.json"],
                  "seeds": [38],
                  "desc": "10차(12/03) 계정1: 모두 E5, γ 0.03. ① 9차 S1 이어 하기 ② P3(거리 3제곱) seed 40·42 ③ 거리 미세조정 2.5·4·5제곱, 군집 안 1제곱 + 사이 3제곱 ④ 다른 모델 비교 LSTM·일반 RNN(γ 0, 참고용)·seRNN 격자 ⑤ 통신성 B3(정규화 없는 C, 크기만 맞춤). 정확도와 함께 파라미터·학습 시간·추론 시간·GPU 메모리를 기록. 11회, 약 15시간. 끊기면 다시 '모두 실행'",
                  "steps": [R("v2_28_e5_self.json", "S1_self_nearest"),
                            R("v2_27_e5_power.json", "P3_E5_dist_pow3", 40), R("v2_27_e5_power.json", "P3_E5_dist_pow3", 42)]
                           + [R("v2_30_e5_tune.json", v) for v in ("A1_E5_pow2_5", "A2_E5_pow4", "A3_E5_pow5", "A4_E5_between_pow3")]
                           + [R("v2_32_e5_arch.json", v) for v in ("F1_E5_lstm", "F2_E5_rnn_g0", "F3_E5_sernn_grid_d3")]
                           + [R("v2_31_e5_comm.json", "B3_P3_comm_raw_rescaled")]},
        "계정2": {"exps": ["v2_29_e5_cluster.json", "v2_30_e5_tune.json", "v2_31_e5_comm.json"], "seeds": [38],
                  "desc": "10차(12/03) 계정2: 모두 E5, γ 0.03. ① 9차 D1·D4 이어 하기 ② D2·D3 seed 40·42 ③ 거리 3제곱 위 D2(크기 상한 35·45)·D3 ④ 통신성 B1(C 없이, 크기만 맞춤)·B2(자기연결 뺀 C). 정확도와 함께 파라미터·학습 시간·추론 시간·GPU 메모리를 기록. 11회, 약 15시간. 끊기면 다시 '모두 실행'",
                  "steps": [R("v2_29_e5_cluster.json", "D1_merge_from30_min4"), R("v2_29_e5_cluster.json", "D4_revive_grace"),
                            R("v2_29_e5_cluster.json", "D2_merge_overlap_sizecap", 40), R("v2_29_e5_cluster.json", "D2_merge_overlap_sizecap", 42),
                            R("v2_29_e5_cluster.json", "D3_single_node_migrate", 40), R("v2_29_e5_cluster.json", "D3_single_node_migrate", 42)]
                           + [R("v2_30_e5_tune.json", v) for v in ("D2_P3_merge_cap35", "D2_P3_merge_cap45", "D3_P3_single_node_migrate")]
                           + [R("v2_31_e5_comm.json", v) for v in ("B1_P3_no_comm", "B2_P3_comm_noself")]},
    }
    for a in PLANS10:
        out = build(a, PLANS10[a], "_10차_미세조정_비교")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS10[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in PLANS9:
        out = build(a, PLANS9[a], "_9차_E5_전체")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS9[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    PLANS7 = {   # 12/02 7차 (계정1): 로컬에서 하던 B2 + 끊긴 E1·E2 (E1·E2는 Drive의 중간 저장에서 이어 감)
        "계정1": {"exps": ["v2_23_cluster_merge_revive.json", "v2_24_obj_improve.json"], "seeds": [38],
                  "desc": "7차(12/02) 계정1: ① E1(칸 12개 이어 붙이기, 안전한 시작)·E2(원래 영상 칸 6개 + 지운 물체 + 스트림 차이) — 끊긴 지점부터 이어 감 → ② B2 군집 통합·분리 + 학습 중 죽은 노드 되살리기(노드마다 방법 9가지). 기존 1단계 인코더, 영상 전부, 120 epoch, γ 0.03. 3회, 약 3–4시간",
                  "steps": [f"run('config/v2_24_obj_improve.json', only='E1_concat_safe', enc=find_enc('{ENC_POOL}'))",
                            f"run('config/v2_24_obj_improve.json', only='E2_stream0_removed', enc=find_enc('{ENC_POOL}'))",
                            f"run('config/v2_23_cluster_merge_revive.json', enc=find_enc('{ENC_POOL}'))"]},
    }
    for a in PLANS7:
        out = build(a, PLANS7[a], "_7차_B2_E1E2")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS7[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in PLANS6:
        out = build(a, PLANS6[a], "_6차_팀원아이디어")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS6[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in PLANS5:
        out = build(a, PLANS5[a], "_5차_물체입력개선")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS5[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in PLANS4:
        out = build(a, PLANS4[a], "_4차_군집통합")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS4[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for a in PLANS3:
        out = build(a, PLANS3[a], "_3차_물체별입력")
        nb = json.loads(out.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            if "def run_exp" in "".join(c["source"]):          # 대기열 칸을 정해진 순서(steps)로 바꾼다
                c["source"] = ENC_EMBED + STEP_CODE + "\n".join(PLANS3[a]["steps"]) + "\nprint('ALL DONE')"
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
