# 군집을 스스로 만드는 3D 공간 배치 RNN — CLEVRER 물리 영상 추론

은닉 뉴런 100개를 3D 공간에 놓고 **학습 중에 뉴런 군집을 옮기고 합치는** 순환 신경망(seRNN)을 만들었습니다. 이 모델은 LSTM·일반 RNN과 비슷한 정확도(약 84%)를 내면서 연결이 몇 개의 군집 안에 모이는 구조(모듈성 Q 0.65, LSTM은 0.12)를 갖습니다. 그래서 은닉층을 여러 코어로 나눠 돌릴 때 코어 사이 통신을 줄여도 정확도가 덜 떨어집니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2026-10 - 2026-12 (대학 딥러닝 수업 4인 팀 프로젝트) |
| 내 역할 | **동적 좌표 방향 리드**: 학습 중 노드·군집을 움직이는 아이디어 제안, 실험 설계·구현, 팀 실험 큐 운영, 최종 모델 선정, 구조·통신 분석, 3D 시각화, 발표 |
| 기술 | Python, PyTorch, NumPy, SciPy, multiprocessing, Three.js 없이 쓴 Canvas 3D 뷰어 |
| 실험 규모 | 실험 설정 40여 개(`v2_05`-`v2_39`), 학습 약 1,370회 (로컬 GPU + 팀 Colab 계정, seed 3개 이상 반복, JSONL ledger로 관리) |
| 데모 | [viewer/seRNN_3D_viewer.html](viewer/seRNN_3D_viewer.html) (내려받아 브라우저로 열면 9개 모델의 뉴런 배치를 돌려 볼 수 있음) |

---

## 1. 문제

- **데이터:** [CLEVRER](http://clevrer.csail.mit.edu/) (물체 충돌 합성 영상 + 질문). 질문 4유형(서술·설명·예측·반사실)을 한 모델로 풉니다.
- **질문:** 뇌처럼 "가까운 뉴런끼리 연결이 싸다"는 공간 제약을 RNN에 주면 성능을 지키면서 **모듈 구조**가 생기는가? 그 구조가 실제로 쓸모가 있는가?
- **기준 모델:** seRNN (Achterberg et al., *Nature Machine Intelligence* 2023). 손실 = 정답 손실 + γ·Σ|W|·D·C (D: 뉴런 사이 거리, C: 통신성).
- **팀에서 나눈 역할:** 좌표를 고정한 정적 실험(3D vs 2D)은 팀원이, **좌표가 학습 중에 바뀌는 동적 실험 방향은 제가** 맡았습니다. 제가 낸 아이디어 중 상당수는 팀원들과 Colab 계정을 나눠 함께 돌렸습니다.

## 2. 내가 한 것

### 2-0. 아이디어에서 최종 모델까지 (2주, 실험 설정 40여 개)

동적 좌표 방향의 실험 흐름입니다. 각 단계의 결과를 보고 다음 아이디어를 냈고, 실행은 제 로컬 GPU와 팀 Colab 계정에 나눠 맡겼습니다. 전체 기록(이유·변경·결과·다음 결정): [docs/experiment_log_dynamic.md](docs/experiment_log_dynamic.md)

| 단계 | 아이디어 | 설정 |
|---|---|---|
| 1. 동적 좌표 기본 비교 | 좌표 학습 · 벡터 스왑 · 역할 스왑 · 배선 비용 스왑 | `v2_05` |
| 2. 배치 구조 | **정육면체 8꼭짓점 군집(8곳 배치)** 제안, 과제 범주별 군집 배정 | `v2_06`, `v2_07`, `v2_13` |
| 3. 노드 이동 | **과제 관련 노드를 해당 군집으로 하나씩 이동**, 학습 후 이동, 거리 감쇠로 위치만으로 망 조절 | `v2_11`, `v2_12`, `v2_14`, `v2_15`, `v2_18` |
| 4. 꺼진 노드 | **죽은 노드 되살리기**(가중치 복사), 과제별 재배치 후 되살리기, 모듈 지도 미세조정 · 손상 복구 | `v2_08`, `v2_10`, `v2_16`, `v2_17` |
| 5. 입력 | 물체별 입력 → **물체 쌍(거리·상대 속도) 입력 E5** (약 +10%p) | `v2_19a`-`v2_19d`, `v2_20`, `v2_24` |
| 6. 군집 단위 조작 | **군집 통째 이동 · 군집 합치기 · 크기 상한**, 되살리기 결합 | `v2_21`-`v2_23`, `v2_25`, `v2_29` |
| 7. 벌점 미세조정 | 거리 거듭제곱 1.5-5제곱, 군집 사이만 제곱, 통신성 항 제거 · 자기연결 벌점 | `v2_26`-`v2_28`, `v2_30`, `v2_31` |
| 8. 공정 비교 · 확정 | 같은 입력의 LSTM · RNN · 격자 비교, 3 seed 통일 재실행, γ 비교 | `v2_32`-`v2_39` |

### 2-1. 동적 좌표 방법 설계·비교 → 최종 모델 "군집 합치기"

학습 중 뉴런 위치를 바꾸는 방법을 단계적으로 만들고 같은 조건(seed 3개)으로 비교했습니다.

| 방법 | 무엇을 하나 | 결과 |
|---|---|---|
| 좌표 학습 | 좌표를 경사로 직접 학습 | 정확도는 유지, 군집이 흐려짐 |
| 자리 교환 · 노드 하나씩 옮기기 | 비용이 줄어드는 쪽으로 노드 재배치 | 80.6 / 83.8로 고정 배치(83.7)보다 낫지 않음. 학습 후에 옮기면 19.7로 무너짐 |
| 군집 통째 이동 | 함께 반응하는 군집을 한 덩어리로 이동 | 정확도 소폭 상승, 하지만 군집이 상자 경계에 눌려 평면이 됨 |
| **군집 합치기 (최종)** | 질문 유형별 반응이 60% 이상 겹치는 두 군집을 한 자리로 합침 (30 epoch부터 10 epoch마다, 크기 45 이하) | **정확도 유지 + 군집 모양 정상 + 모듈성 최고** |

![군집 합치기 규칙](docs/images/merge_rule.png)

구현: [sernn/train.py](sernn/train.py)의 `cluster_merge_step` (`snap_merge` 분기), 설정: [sernn/config/v2_37_unified.json](sernn/config/v2_37_unified.json)의 `U6_merge_only`.

### 2-2. 입력과 배치 개선

- **입력 E5:** 기존 입력(영상 요약 + 질문·보기)에 물체별 벡터와 물체 쌍(거리·상대 속도)을 더함 → 모든 모델이 약 10%p 오름 (격자 seRNN 71.4 → 81.2, LSTM 76.0 → 84.9).
- **배치:** 격자 → 정사면체 4군집 → 정육면체 8꼭짓점 배치. 거리 거듭제곱 1 → 2 → 3제곱으로 바꾸며 81.1 → 83.1 → 83.7.

### 2-3. 분석 도구 (모두 직접 작성)

| 스크립트 | 무엇을 재나 |
|---|---|
| [module_all.py](sernn/analysis/module_all.py) | 군집이 없는 모델(LSTM·RNN)까지 같은 방식으로 모듈성 Q 계산 |
| [cluster_eval.py](sernn/analysis/cluster_eval.py) | 군집 하나를 끄면 질문 유형별로 얼마나 떨어지는지 (같은 크기 무작위 끄기와 비교) |
| [comm_budget.py](sernn/analysis/comm_budget.py), [core_cut.py](sernn/analysis/core_cut.py) | 은닉층을 코어 4개로 나누고 코어 사이 연결을 일부만 남겼을 때의 정확도 |
| [core_sim.py](sernn/analysis/core_sim.py) | 실제 CPU 프로세스 4개에 나눠 돌리며 주고받는 데이터 양·시간 측정 |
| [mem_test.py](sernn/analysis/mem_test.py), [memory_check.py](sernn/analysis/memory_check.py) | 앞 k단계 영상을 다른 영상으로 바꿔 얼마나 오래 기억하는지 |
| [infer_time.py](sernn/analysis/infer_time.py), [unify.py](sernn/tools/unify.py) | 추론 시간, 여러 장비 ledger를 seed별 한 표로 통합 |
| [make_multi_viewer.py](sernn/viz/make_multi_viewer.py) | 학습된 뉴런 좌표·연결·활성을 3D 인터랙티브 HTML로 내보냄 |

## 3. 결과

시험 데이터(영상 12500-14999), 4유형 평균 정확도 mean4, seed 38/40/42 평균. 노드 100개, 120 epoch.

| 모델 | 정확도 (%) | 모듈성 Q | epoch당 학습 시간 |
|---|---|---|---|
| LSTM | 84.9 | 0.12 | 29초 |
| 일반 RNN (공간 벌점 없음) | 84.5 | 0.16 | 39초 |
| seRNN 격자 (원 논문식) | 81.2 | 0.07 | 42초 |
| seRNN 8곳 고정 (3제곱) | 83.7 | - | - |
| **최종: 군집 합치기** | **84.0 ± 0.5** | **0.65** | 66초 |

- 최종 모델은 격자 seRNN보다 +3.0%p (Welch p = 0.002). LSTM과는 -0.9%p (p = 0.07), 일반 RNN과는 -0.5%p (p = 0.30)로 통계적으로 구분되지 않습니다.
- **모듈성 Q가 뜻하는 것:** 강한 연결 중 같은 모듈 안에 있는 비율이 무작위 기대보다 얼마나 높은가. 최종 모델은 99%가 모듈 안(무작위 기대 31%), LSTM은 41%(기대 29%).

**통신 실험** (은닉 100개를 코어 4개에 25개씩 나누고 코어 사이 연결 중 강한 5%만 남김, seed 3개 평균):

| 모델 | 전체 연결 | 코어 사이 5%만 |
|---|---|---|
| LSTM | 84.9 | 57.6 |
| 일반 RNN | 84.5 | 약 31 |
| 최종 (군집 합치기) | 84.0 | 69.0 (seed별 83.4 / 62.7 / 60.9) |

CPU 프로세스 4개로 실제로 나눠 돌리면(시험 8,192문제), 최종 모델 seed 38은 코어 사이 데이터가 374MB → 107MB, 시간이 0.46초 → 0.27초로 줄었습니다.

![결과 요약](docs/images/comm_result.png)

![3D 뷰어](docs/images/viewer_slide.png)

## 4. 한계 (솔직하게)

- **정확도를 올린 것은 아닙니다.** LSTM·RNN과 같은 수준이고, 장점은 구조(모듈성)와 그로 인한 통신 절감입니다.
- **seed 편차가 큽니다.** 통신 5% 조건에서 seed 38은 83.4%지만 seed 40/42는 60%대입니다. 공간 벌점이 강한 고정 배치 모델도 통신 절감에 강해서, "합치기"만의 효과로 단정할 수 없습니다.
- **군집 끄기 결과는 "의존도"이지 "전담"이 아닙니다.** 같은 크기 무작위 끄기도 비슷하게 떨어지는 경우가 있습니다.
- **기억은 LSTM이 가장 깁니다.** 앞 20단계를 바꾸면 LSTM -56.5, 최종 -52.9%p로 LSTM이 더 많이 의존합니다(게이트 기억).
- **통신 실험은 시뮬레이션입니다.** 뉴로모픽 칩 등 실제 하드웨어 전력은 재지 않았습니다.
- 영상 인식은 공개된 NS-DR 물체 검출 결과를 입력으로 써서 다루지 않았습니다.

## 5. 저장소 구조

```text
├── README.md, requirements.txt
├── sernn/                      # PyTorch 코드
│   ├── prep.py, precompute.py, train.py, model.py, contrib.py, module_analysis.py, rle.py   # 데이터 캐시·학습 코어
│   ├── analysis/               # 분석: 모듈성·군집 끄기·통신 예산·코어 4개 실행·기억·추론 시간
│   ├── viz/                    # 3D 뷰어 생성, 모듈·과제 그림
│   ├── tools/                  # 결과 통합, Colab 노트북 생성 등 보조 도구
│   ├── config/                 # 실험 설정 JSON (v2_00 - v2_39). 최종: v2_37_unified.json → U6_merge_only
│   ├── enc_shared/             # 1단계 사전학습 입력 인코더 (작은 .pt)
│   ├── results/, results_ref/  # 실행 ledger와 실행별 결과 JSON (가중치 제외), 팀 Colab ledger
│   ├── logs/                   # 분석 결과 JSON
│   └── notebooks/              # Colab 실행 노트북
├── viewer/                     # 3D 인터랙티브 뷰어 (단일 HTML)
├── docs/
│   ├── experiment_log_dynamic.md   # 내 실험 기록 전체 (160여 개 실험)
│   ├── team_README_static.md       # 팀원의 정적 좌표 실험 README (원본 보존)
│   ├── data.md, references.md      # 데이터 받는 법, 참고 문헌
│   └── decisions/, meetings/, notes/, plan/, images/
└── archive/
    ├── k_series/               # v2 이전 내 파이프라인(k1-k11, NS-DR 검출 입력)과 결과
    └── team_experiments/       # 11월 팀 실험 목록과 다른 팀원 결과(JUN)
```

## 6. 실행

```bash
pip install -r requirements.txt
# CLEVRER 질문 파일과 derender_proposals.zip을 local/clevrer/에 둔다 (docs/data.md, sernn/README.md 참고)
cd sernn
python prep.py                                           # 데이터 캐시 (한 번)
python train.py --exp config/v2_37_unified.json --only U6_merge_only --seeds 38 \
                --set train.encoder="enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt"
python analysis/module_all.py                                     # 모듈성 Q
python analysis/comm_budget.py                                    # 통신 예산 실험
python viz/make_multi_viewer.py                              # viewer/seRNN_3D_viewer.html 생성
```

GPU 1장(RTX 4070 Ti)에서 최종 모델 1회 학습은 최대 약 2시간(120 epoch × 66초, 검증이 30 epoch 동안 오르지 않으면 조기 종료)입니다.

## 7. 협업과 출처

- **원 저장소:** [calico-cat17/DeepLearning-research](https://github.com/calico-cat17/DeepLearning-research). 팀원이 팀 전체 결과를 모아 정리한 저장소이며, 이 저장소는 그 커밋 이력과 제 이전 이력(k 시리즈)을 합쳐 제 작업을 더했습니다.
- **팀원 작업:** v2 공유 학습 파이프라인(`prep.py`, `precompute.py`, `model.py`, `train.py` 기본 구조)과 정적 좌표 실험(→ [docs/team_README_static.md](docs/team_README_static.md)), `experiments/JUN`.
- **제 작업:** 동적 좌표 방향의 아이디어와 실험 설계(2-0의 `v2_05`-`v2_39`, 일부는 팀원과 나눠 실행), `train.py`의 노드·군집 이동·합치기·되살리기, 입력 E5와 배치 실험, `sernn/`의 분석·시각화 스크립트, [docs/experiment_log_dynamic.md](docs/experiment_log_dynamic.md), [archive/k_series/](archive/k_series/)의 이전 파이프라인, 발표 자료.
- **이전 작업 (archive/k_series):** v2 이전에 제가 만든 NS-DR 검출 입력 파이프라인과 k1-k11 실험(정사면체 군집, 위치·역할 스왑, γ 비교, 군집 간 벌점, L1 대조). 이 저장소의 앞선 커밋 2개가 그 기록입니다.
- **참고:** Achterberg et al. (2023) seRNN · Yi et al. (2020) CLEVRER · NS-DR 공개 물체 검출 결과.
