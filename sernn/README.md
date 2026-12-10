# 최신 모델 v2 — 정적 모듈화 seRNN (PyTorch)

CLEVRER 영상 질의응답을 푸는 seRNN 코드. 동결된 질문 조건 인코더 위에 노드 100개 순환 코어를 놓고, 노드 좌표와 공간 벌점으로 군집 구조를 만든다. 이 폴더만 있으면 작성자 로컬과 같은 설정·같은 실행 ID로 실험을 다시 돌릴 수 있다.

## 1. 준비

**환경** — 작성자 실행 환경. 다른 버전도 돌아가지만, 결과를 똑같이 맞추려면 같은 버전이 가장 가깝다.

| | 로컬 (CPU) | 코랩 (GPU, 결과 대부분) |
|---|---|---|
| Python | 3.14.6 | 3.13.16 |
| torch | 2.15.0+cpu | 2.14.1+cu130 (Tesla T4) |
| numpy | 2.5.4 | 2.4.6 |

```bash
pip install -r requirements.txt   # 저장소 맨 위에서
```

**데이터** — 저장소 루트의 `local/clevrer/`에 둔다(`local/`은 git에 올라가지 않는다). 코드는 이 위치를 상대 경로로 찾는다.

```
local/clevrer/
  raw/train.json                    https://data.csail.mit.edu/clevrer/questions/train.json
  raw/validation.json               https://data.csail.mit.edu/clevrer/questions/validation.json
  derender/derender_proposals.zip   https://data.csail.mit.edu/clevrer/derender_proposals.zip
```

```bash
cd sernn
python prep.py          # local/clevrer/cache_v2/ 생성 (한 번, 약 230MB)
```

다른 곳에 데이터를 두려면 `CLEVRER_ROOT=<경로> python prep.py`로 만들고, 학습 때 `--set paths.cache="<경로>/cache_v2"`를 붙인다. 경로는 실행 ID에 들어가지 않는다.

## 2. 실행

> 폴더: 학습 코어(`prep.py`, `precompute.py`, `train.py`, `model.py`, `contrib.py`, `module_analysis.py`, `rle.py`)는 이 폴더에, 분석은 `analysis/`, 시각화는 `viz/`, 보조 도구는 `tools/`에 있다. 하위 폴더 스크립트도 `sernn/`에서 `python analysis/comm_budget.py`처럼 실행한다(스크립트가 스스로 `sernn/` 기준으로 경로를 잡는다).

```bash
# 설정 확인만 (실행 ID 출력)
python train.py --exp config/v2_33_act_train.json --dry-run

# 한 조건 · 한 seed
python train.py --exp config/v2_36_stage1_act_train.json --only R4_D2_P3_merge_cap45_2d --seeds 40 \
                --set train.encoder="enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt"
```

- 설정 파일: `config/base.json`이 기본값, `config/v2_XX_*.json`의 `set`은 모든 조건에 적용, `variants`는 비교 조건, `seeds`는 seed 목록. `--only`로 조건, `--seeds`로 seed를 고른다.
- 1단계 인코더: `enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt`. 9차 이후 모든 실험이 이 인코더를 쓴다. 다시 학습하지 않으려면 위처럼 `train.encoder`로 지정한다.
- 결과: `results/ledger.jsonl`(설정·정확도·시간), `results/weights/`, `results/activity/`. 끊기면 같은 명령으로 이어 간다.
- 실행 ID = `실험__조건__s<seed>__<설정 해시>`. 같은 ID면 같은 설정이다. `results_ref/`의 작성자 ledger와 ID·수치를 비교하면 된다.

## 3. 공통 조건 (작성자 실험)

- 영상 15,000개: 학습 0–9999 / 검증 10000–12499 / 시험 12500–14999. 프레임 0, 5, …, 125 고정.
- 노드 100개, 공간 벌점 γ 0.03, 120 epoch(검증이 30 epoch 동안 오르지 않으면 멈춤), batch·학습률은 `config/base.json`.
- 주 지표 mean4 = (서술 전체 + 설명 + 예측 + 반사실) ÷ 4, 시험 데이터. 설계 결정은 검증 데이터로 한다.
- 입력은 E5(기존 입력 + 물체별 벡터 + 물체 쌍 거리·상대 속도)로 고정.
- `train.act_split`: 학습 중 노드 활동(군집 겹침·역할)을 읽는 데이터. 11차부터 `"train"`(기본값 `"val"`은 12/04까지 실행 재현용).

## 4. 주요 설정 파일

| 파일 | 내용 |
|---|---|
| `v2_00_stage1.json` | 1단계 인코더 학습 |
| `v2_24_obj_improve.json` | E3·E4·E5 입력 비교 (E5_pairs가 기준 입력) |
| `v2_26`–`v2_28` | 벌점 거리 거듭제곱, 자기연결 벌점, leak 학습 |
| `v2_29_e5_cluster.json` | 군집 방법 D1–D4 (거리 제곱 위) |
| `v2_30_e5_tune.json` | 거리 2.5·4·5제곱, 3제곱 위 D2(크기 상한 35·45)·D3 |
| `v2_31_e5_comm.json` | 통신성 C 변형 |
| `v2_32_e5_arch.json` | LSTM·일반 RNN·seRNN 격자 비교 |
| `v2_33_act_train.json` | D2 3제곱 상한 45, 활동 = 학습 데이터 (현재 주 후보) |
| `v2_34_learned_layout.json` | 학습된 배치로 처음부터 (R5) |
| `v2_35_lstm_param_matched.json` | 파라미터를 맞춘 LSTM (은닉 26) |
| `v2_36_stage1_act_train.json` | 11차 1단계 (상한 35, D3, R1, R2, R4 2D) |

## 5. 분석 스크립트

| 파일 | 내용 |
|---|---|
| `analysis/cluster_final_check.py` | 군집 끄기 vs 같은 크기 무작위 끄기, 꺼진 노드, 특이성 (검증 20,000개) |
| `viz/plot_cluster_task.py` | 군집 × 과제 영향 히트맵 |
| `module_analysis.py`, `viz/plot_modules.py`, `analysis/lesion.py` | 특화 노드·공간 응집도·구조-역할 NMI, 손상 분석 |
| `analysis/shuffle_check.py`, `analysis/fairness_check.py` | 영상 섞기·누수 점검 |
| `analysis/speed_check.py` | 학습 step 시간 분해, 속도 개선 시 결과 동일 여부 |
| `viz/make_viewer.py` + `viz/viewer_template.html` | 3D 노드·연결 뷰어 |
| `tools/make_colab.py` | 코랩 노트북 생성 (`notebooks/`는 11차 노트북) |

## 6. 폴더

```
config/        실험 설정 (base.json + v2_00–v2_36)
enc_shared/    1단계 인코더 가중치 (E5 기준, 슬롯 인코더)
notebooks/     11차 코랩 노트북 (코드·인코더 내장, 구글 드라이브 경로 사용)
results_ref/   작성자 실행 기록 ledger (계정·차수별). 가중치는 넣지 않았다
```
