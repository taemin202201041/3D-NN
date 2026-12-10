# seRNN on CLEVRER (NS-DR 검출 입력, PropNet 없음)

이 저장소만 있으면 지금까지의 모델(`k1`-`k11` 시리즈)을 그대로 다시 학습하고 분석할 수 있습니다. 실험 일지는 `notes/NOTES_nsdr.md`입니다.
모델의 모든 세부 사항은 [BASELINE_SPEC.md](BASELINE_SPEC.md)에 있습니다.

## 1. 폴더 구성

| 경로 | 내용 |
|---|---|
| `run.py` | 학습과 평가 진입점. 설정 파일을 읽어 변형(variant) x 시드마다 한 번씩 학습 |
| `dataset.py`, `nsdr_input.py`, `questions.py`, `perception.py` | NS-DR proposals와 공식 질문을 슬롯 표 + 단어 id로 바꿔 `cache/`에 저장 |
| `model.py` | 질문 조건부 슬롯 인코더(입력부), 읽기층, 정답 마스크 |
| `rnn.py` | seRNN 코어, 공간 벌점(communicability), LSTM, 풀링 코어 |
| `layout.py`, `clustering.py`, `topology.py` | 노드 3D 배치(격자, 정사면체 군집), 노드 이동(위치 학습, 스왑, 역할 스왑) |
| `metrics.py`, `results.py` | 4유형 지표, 결과 파일과 실행 기록(ledger) |
| `viz_nodes.py`, `cluster_roles.py`, `node_ablation.py` | 분석: 노드 군집과 사용 비율, 군집 끄기와 탐침, 노드 하나씩 끄기 |
| `eval_splits.py`, `plot_splits.py`, `plot_epochs.py` | 학습/검증/평가 정확도 표와 그림 |
| `make_viewer.py`, `viewer_template.html` | 노드 3D 뷰어 `results/viewer/node_viewer.html` |
| `run_job.sh`, `jobs_k*.txt` | 변형 x 시드를 2개씩 동시에 돌리는 작업 목록 (`jobs_k67.txt` = k6 + k7) |
| `analysis/cluster_purity.py`, `analysis/self_connections.py` | 노드 일치율과 무작위 대조(p), 자기연결 세기와 자기연결을 끈 정확도 |
| `config/` | `base.json` + 실험 파일. 실험 파일의 `set`이 base를 덮고, `variants`가 다시 덮음 |
| `results/` | 비교에 필요한 시리즈의 결과(아래 3장) |
| `notes/NOTES_nsdr.md` | 실험 일지 (k 시리즈 결과와 해석) |
| `results/RESULTS_history.md` | 지금까지 돌린 모든 실험의 자동 요약표 (과거 이력) |

## 2. 데이터 준비 (각자 가진 데이터를 연결)

데이터는 저장소에 넣지 않았습니다. 필요한 것은 두 가지입니다.

| 필요한 것 | 기본 위치 (저장소 폴더 기준) | 바꾸는 설정 키 |
|---|---|---|
| CLEVRER 공식 질문 (program 포함). 공식 `train.json`을 `official_questions_train.json`, `validation.json`을 `official_questions_validation.json`으로 | `../data_large_v1/data_large_v1/cache/` | `paths.official_questions_dir` |
| NS-DR Mask R-CNN 검출 결과 `processed_proposals/sim_00000.json` ... (chuangg/CLEVRER README의 구글 드라이브 링크) | `data/clevrer_nsdr/processed_proposals/` | `paths.nsdr_dir` (`processed_proposals/`의 부모 폴더) |

- 위치가 다르면 `config/base.json`의 `paths`에 두 키를 추가하세요. 예: `"nsdr_dir": "D:/clevrer_nsdr", "official_questions_dir": "D:/clevrer/questions"`.
- 영상 0-14999의 proposals를 읽어 캐시를 만듭니다. 없는 영상은 0으로 채우고 개수를 출력합니다.
- 첫 실행 때 `cache/nsdr_word_seq_t38_fit0-4000_..._proposals/`가 만들어지고, 그 뒤로는 캐시를 씁니다.

## 3. 같이 올린 결과 (`results/`)

| 시리즈 | 분할 | 내용 |
|---|---|---|
| `k5a_pool_6k` | 6천 (0-3999 / 4000-4999 / 5000-5999) | 입력부 사전학습 (풀링 코어) |
| `k5b_cores_6k` | 6천 | **지금 기준**: 일반 seRNN, LSTM, E2 역할 스왑, 위치 + 최소거리 x 3프레임 평균 있음/없음 |
| `k1_pool_noprop` | 1만 5천 (0-9999 / 10000-12499 / 12500-14999) | 입력부 사전학습 |
| `k2_tetra4_noprop` | 1만 5천 | 정사면체 위치 학습 + 최소거리, 벡터 매칭 스왑 |
| `k3_compare_noprop` | 1만 5천 | 일반 seRNN, LSTM, 정사면체 고정 |
| `k4_roles_noprop` | 1만 5천 | 군집 역할 유도 6가지 (A, B, B 강하게, C, D, E2) |
| `k6_seeds_6k` | 6천 | k5 비교를 시드 39, 40으로 반복 |
| `k7_balance_6k` | 6천 | 질문 유형별 손실 균형 (`train.type_balance`) |
| `k8_posrole_6k` | 6천 | 위치 학습 + 역할 스왑 (`position_role`), 시드 38/39/40 |
| `k9_gamma_6k`, `k10_gamma0_6k` | 6천 | 노드 고정, 공간 벌점 γ 0.01 / 0.003 / 0.001 / 0, 시드 38/39 |
| `k11_cross_6k` | 6천 | γ 0.01에서 일반 seRNN, E2, D(군집 사이 벌점 3배), D + E2, E2 + L1(공간 없는 대조군), 시드 38/40/42/44/46 (올린 시점에 끝난 시드만 포함) |

- `results/runs/<run_id>.json`: 설정 전체, 에포크별 기록, 평가 지표(`metrics.test`).
- `results/weights/`, `results/coords/`: 가장 좋은 검증 에포크의 가중치와 노드 좌표. 다시 학습하지 않고 바로 분석할 수 있습니다.
- `results/ledger.jsonl`: 위 실행들의 기록. `run.py`는 여기에 이미 있는 실행을 건너뛰고, `frontend_from: match:<실험>`도 여기서 입력부 가중치를 찾습니다.
- `results/figs/`: 분석 결과 JSON과 그림. `splits_acc_6k.png`(6천), `splits_acc.png`(1만 5천), `epochs_acc.png`.
- `results/viewer/node_viewer.html`: 브라우저로 여는 노드 3D 뷰어.

## 4. 실행

```bash
pip install -r requirements.txt


# 0) 올린 결과를 지우지 않고 처음부터 다시 학습하려면 --rerun 을 붙입니다 (없으면 ledger에 있는 실행은 건너뜀)

# 1) 입력부 사전학습 (6천 분할, 약 12분)
python -X utf8 run.py --exp config/k5a_pool_6k.json --rerun

# 2) 코어 비교 (입력부는 1)에서 복사해 고정). 변형 하나씩:
python -X utf8 run.py --exp config/k5b_cores_6k.json --only sernn_static --seeds 38 --rerun
python -X utf8 run.py --exp config/k5b_cores_6k.json --only E2_role_swap --seeds 38 --rerun
#    변형 이름: sernn_static, lstm, E2_role_swap, position_mindist, 그리고 각각 _avg3 (3프레임 평균)
#    전체를 2개씩 동시에:  EXTRA_ARGS=--rerun bash -c "cat jobs_k5.txt | xargs -P 2 -L 1 bash run_job.sh"

# 3) 분석 (<run 앞부분> 예: k5b_cores_6k__E2_role_swap__s38)
python -X utf8 viz_nodes.py <run 앞부분> --max_samples 10000   # 군집 나누기 + 군집 사용 비율 (cluster_roles 전에 필요)
python -X utf8 cluster_roles.py <run 앞부분>                    # 군집 끄기, 탐침, 시간 프로필
python -X utf8 node_ablation.py <run 앞부분>                    # 노드 100개를 하나씩 끄기
python -X utf8 eval_splits.py <run 앞부분> ...                  # 학습/검증/평가 4유형 정확도
python -X utf8 plot_splits.py k5                                 # 6천 분할 그림 (15k = 1만 5천 분할)
python -X utf8 make_viewer.py                                    # 노드 3D 뷰어 갱신
```

- 다른 시드는 `--seeds 39` 처럼 줍니다.
- k6-k11도 같은 방식입니다. 예: `python -X utf8 run.py --exp config/k11_cross_6k.json --only DE2_cross3 --seeds 40 --rerun`, 전체는 `cat jobs_k11.txt | xargs -P 2 -L 1 bash run_job.sh`.
- 노드 일치율: `python -X utf8 analysis/cluster_purity.py k11_cross_6k__` (node_ablation 결과 필요), 자기연결: `python -X utf8 analysis/self_connections.py <run 앞부분> ...`.
- 1만 5천 분할 실험은 `config/k1_pool_noprop.json` → `k3_compare_noprop.json`, `k2_tetra4_noprop.json`, `k4_roles_noprop.json` 순서입니다.
- 설정 하나만 바꿔 보려면 `--set model.leak_alpha=0.3` 처럼 덮어씁니다.

## 5. 지금 결과 요약 (6천 분할, 평가 5000-5999, 질문당 4유형 평균 %)

**γ 0.01, k11, 시드 38/40/42 평균** (시드 44, 46 추가 예정)

| 모델 | 서술 | 설명 | 예측 | 반사실 | 평균 | 군집 안 연결 (무작위 0.24) | 군집 끄기 선택도 (무작위 0.25) |
|---|---|---|---|---|---|---|---|
| 일반 seRNN | 71.4 | 70.9 | 58.9 | 27.0 | 57.0 | - | 0.33-0.35 |
| E2 역할 스왑 | 71.7 | 71.0 | 58.6 | 27.8 | 57.3 | 0.44-0.45 | 0.44-0.46 |
| D 군집 사이 벌점 3배 | 70.4 | 68.8 | 58.5 | 26.1 | 56.0 | 0.73-0.77 | 0.48-0.51 |
| D + E2 | 70.3 | 70.1 | 57.3 | 26.2 | 56.0 | 0.70-0.71 | 0.55-0.63 |
| E2 + L1 (공간 없음) | 70.5 | 70.3 | 57.6 | 27.2 | 56.4 | 0.28-0.29 | 0.32-0.38 |
| 참고: LSTM (k5/k6) | 72.4 | 71.9 | 59.8 | 29.2 | 58.3 | - | - |

**γ에 따른 변화 (E2, k5/k6/k9/k10, 시드 2-3개 평균)**

| γ | 정확도 | 군집 안 연결 | 군집 끄기 선택도 |
|---|---|---|---|
| 0.03 | 54.2 | 0.46 | 0.51 |
| 0.01 | 56.6 | 0.45 | 0.45 |
| 0.003 | 57.6 | 0.35 | 0.38 |
| 0.001 | 57.5 | 0.29 | 0.36 |
| 0 | 57.6 | 0.24 | 0.34 |

요점
- 군집 분리는 공간 거리 벌점이 만듭니다. 거리를 뺀 L1 대조군은 같은 자리 바꾸기를 해도 분리되지 않습니다.
- γ가 클수록 분리는 강하고 정확도는 낮습니다. γ 0이면 공간이 쓰이지 않는 일반 RNN이므로 γ 0.01-0.03을 씁니다.
- 노드 위치 학습은 정확도가 조금 높지만 노드 60-78개가 한 군집으로 몰려 군집 해석이 사라집니다.
- 노드 일치율(`cluster_purity.py`)은 E2의 자리 정렬만으로도 높게 나오므로(γ 0에서도 0.68-0.79) 군집 안 연결 비율과 군집 끄기 선택도를 함께 봐야 합니다.
- 자기연결은 공간 벌점을 받지 않아(거리 0) γ가 클수록 비중이 커집니다 (γ 0: 2%, 0.01: 21%, 0.03: 57%). 끄면 모든 모델이 거의 찍는 수준이 됩니다.

1만 5천 분할 결과와 군집 분석 세부는 BASELINE_SPEC.md 6장과 `notes/NOTES_nsdr.md`에 있습니다.
