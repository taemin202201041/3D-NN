# 3차원 공간 배치 RNN(seRNN)의 군집 구조와 CLEVRER 다중과제 추론

딥러닝 팀 프로젝트 (4인, 2026-10 - 2026-12)

은닉 노드에 3차원 좌표를 주고 먼 연결에 벌점을 주는 공간 제약 RNN(seRNN)으로 물리 영상 질의응답 데이터셋 CLEVRER를 풀었습니다. 그리고 질문 유형별로 어떤 노드 군집이 쓰이는지 관찰했습니다. 관찰한 내용을 바탕으로 학습 중에 노드와 군집을 옮기거나 합치는 방법을 비교했고, 최종 모델로 **군집 합치기**를 골랐습니다.

## 개요

- **배경:** seRNN(Achterberg et al., 2023)은 단일 과제에서 공간 제약이 모듈 구조를 만든다는 것을 보였습니다. 우리는 이를 4가지 질문 유형(서술·설명·예측·반사실)을 한 모델로 푸는 다중과제 추론으로 넓혔습니다.
- **목표:**
  1. 다중과제에서 과제별 군집이 생기는지 확인합니다.
  2. 관찰한 군집 구조를 모델 설계에 반영합니다.
  3. 군집 구조가 실제로 쓸모 있는지 확인합니다. 은닉층을 여러 코어로 나눴을 때의 코어 사이 통신으로 확인합니다.
- **비교 모델:** LSTM, 일반 RNN(공간 벌점 없음), 원 논문식 seRNN(5×5×4 격자). 모두 같은 입력과 같은 노드 수 100개를 씁니다.

## 데이터와 전처리

| 항목 | 내용 |
|---|---|
| 데이터 | [CLEVRER](http://clevrer.csail.mit.edu/) (Yi et al., ICLR 2020). 물체 충돌 합성 영상과 질문 |
| 분할 | 영상 15,000개: 학습 0-9999 / 검증 10000-12499 / 시험 12500-14999 (공식 validation을 검증과 시험으로 나눔) |
| 영상 입력 | 128프레임 중 5프레임 간격 26장. 공개된 NS-DR 물체 검출 결과(Mask R-CNN)에서 물체별 위치·속도·색·모양·재질을 계산하고, 물체 쌍의 거리·상대 속도를 더함 |
| 질문 입력 | 단어 임베딩(300차원, 직접 학습)으로 질문 평균과 보기 평균을 만듦 |
| 순환 입력 | 단계마다 1,624차원 × 38단계 (관찰 26 + 빈 단계 12) |
| 평가 | 4유형 평균 정확도(mean4). 객관식은 한 문제의 보기를 모두 맞혀야 정답 |

데이터는 저장소에 넣지 않았습니다. 받는 방법은 [docs/data.md](docs/data.md)에 있습니다.

## 방법

손실 = 정답 손실 + γ · Σ |W| · 거리^p · 통신성 (γ = 0.03, p = 3)

1. **배치:** 노드 100개를 정육면체 8꼭짓점에 군집으로 나눠 놓고 시작합니다.
2. **관찰:** 군집을 하나씩 꺼 보며 질문 유형별 정확도 하락을 봅니다.
3. **동적 좌표 비교:** 학습 중 배치를 바꾸는 방법을 같은 조건(seed 3개)으로 비교했습니다.

| 방법 | 내용 | 정확도 (%) |
|---|---|---|
| 고정 배치 (3제곱) | 정육면체 8곳 고정 | 83.7 |
| 좌표 학습 | 좌표를 경사로 학습 | 84.6 |
| 노드 하나씩 옮기기 | 과제 관련 노드를 해당 군집으로 이동 | 83.8 |
| 자리 맞바꾸기 | 서로 끌리는 두 노드 교환 | 80.6 |
| **군집 합치기 (최종)** | 질문 유형별 반응이 60% 이상 겹치는 두 군집을 합침 (30 epoch부터 10 epoch마다, 크기 45 이하) | **84.0** |

![군집 합치기](docs/images/merge_rule.png)

## 결과

시험 데이터, seed 38/40/42 평균.

| 모델 | mean4 (%) | 모듈성 Q | epoch당 학습 시간 |
|---|---|---|---|
| LSTM | 84.9 | 0.12 | 29초 |
| 일반 RNN | 84.5 | 0.16 | 39초 |
| seRNN 격자 (원 논문식) | 81.0 | 0.07 | 42초 |
| **군집 합치기 (최종)** | **84.0 ± 0.5** | **0.65** | 66초 |

- 최종 모델은 격자 seRNN보다 3.0%p 높고(p = 0.002), LSTM·일반 RNN과는 통계적으로 차이가 없습니다.
- 모듈성은 가장 높습니다. 강한 연결 중 같은 묶음 안에 있는 비율이 최종 모델은 99%(무작위 기대 31%), LSTM은 41%(기대 29%)입니다.
- **거리 거듭제곱:** 1 → 2 → 3제곱으로 바꾸면 정확도가 81.1 → 83.1 → 83.7로 오르고, 꺼진 노드는 57개에서 4개로 줄었습니다.
- **입력:** 물체별 입력과 물체 쌍 입력을 더하면 모든 모델이 약 10%p 올랐습니다.

**코어 분할 통신 실험:** 은닉 노드 100개를 코어 4개에 25개씩 나누고, 코어 사이 연결 중 강한 5%만 남겼습니다.

| 모델 | 전체 연결 | 코어 사이 5%만 |
|---|---|---|
| LSTM | 84.9 | 57.6 |
| 일반 RNN | 84.5 | 약 31 |
| 군집 합치기 | 84.0 | 69.0 (seed별 83.4 / 62.7 / 60.9) |

CPU 프로세스 4개로 나눠 실제로 실행하면(시험 8,192문제, seed 38) 코어 사이 데이터가 374MB → 107MB, 시간이 0.46초 → 0.27초로 줄었습니다.

![결과](docs/images/comm_result.png)

### 3D 뷰어

[viewer/seRNN_3D_viewer.html](viewer/seRNN_3D_viewer.html)은 9개 모델의 학습된 노드 배치와 연결, 활동을 브라우저에서 돌려 볼 수 있는 단일 HTML 파일입니다.

![3D 뷰어](docs/images/viewer_slide.png)

## 한계와 추후 연구

- **한계**
  - 군집 구조는 얻었지만 정확도는 LSTM·일반 RNN과 같은 수준입니다.
  - 합쳐지는 모양이 학습마다 달라서(군집 3-4개, 최대 39개) 통신 실험 결과의 seed 편차가 큽니다.
  - 기억 유지는 LSTM이 가장 깁니다.
  - 통신 실험은 시뮬레이션이며 실제 칩 측정이 아닙니다.
- **추후 연구**
  - 군집 수·크기를 코어에 맞춘 합치기
  - 안 쓰이는 군집 되살리기
  - 과제가 뚜렷이 나뉘는 다른 데이터셋으로 검증
  - 3D 적층 칩의 층 방향 비용과 발열을 반영한 배치·통신 비용 검증

## 저장소 구조

```text
├── sernn/                      # PyTorch 코드
│   ├── prep.py, precompute.py, train.py, model.py, contrib.py, module_analysis.py, rle.py
│   ├── analysis/               # 모듈성, 군집 끄기, 통신 예산, 코어 분할 실행, 기억, 추론 시간
│   ├── viz/                    # 3D 뷰어 생성, 그림
│   ├── tools/                  # 결과 통합, Colab 노트북 생성
│   ├── config/                 # 실험 설정 (v2_00 - v2_39). 최종: v2_37_unified.json의 U6_merge_only
│   ├── enc_shared/             # 1단계 사전학습 입력 인코더
│   ├── results/, results_ref/  # 실행 기록(ledger)과 실행별 결과 JSON
│   ├── logs/                   # 분석 결과 JSON
│   └── notebooks/              # Colab 노트북
├── viewer/                     # 3D 뷰어
├── docs/                       # 실험 기록, 설계 결정, 회의록, 참고 문헌, 그림
└── archive/                    # 이전 버전 코드(k 시리즈)와 11월 실험 기록
```

## 실행

```bash
pip install -r requirements.txt
# CLEVRER 질문 파일과 derender_proposals.zip을 local/clevrer/에 둔다 (docs/data.md)
cd sernn
python prep.py
python train.py --exp config/v2_37_unified.json --only U6_merge_only --seeds 38 \
                --set train.encoder="enc_shared/v2_00_stage1__pool__s38__0b1b5f00.pt"
python analysis/module_all.py          # 모듈성 Q
python analysis/comm_budget.py         # 코어 분할 통신 실험
python viz/make_multi_viewer.py        # 3D 뷰어 생성
```

자세한 설정은 [sernn/README.md](sernn/README.md)에 있습니다. RTX 4070 Ti 한 장으로 최종 모델을 한 번 학습하는 데 최대 약 2시간이 걸립니다.

## 역할 분담

| 담당 | 내용 |
|---|---|
| calico-cat17 | 공유 학습 파이프라인(v2), 정적 좌표 실험(3D vs 2D), 저장소 정리 |
| taemin202201041 | 동적 좌표 실험(노드·군집 이동, 군집 합치기)과 최종 모델, 입력 개선, 구조·통신 분석, 3D 뷰어 |
| 팀원 | 추가 실험([archive/team_experiments/JUN](archive/team_experiments/JUN)), 문헌 조사 |
| 공동 | 연구 주제와 실험 조건 결정, 보고서, 발표 |

실험 기록: [docs/experiment_log_dynamic.md](docs/experiment_log_dynamic.md) (동적 좌표), [docs/team_README_static.md](docs/team_README_static.md) (정적 좌표)

## 참고 문헌

- Achterberg et al. (2023). Spatially embedded recurrent neural networks reveal widespread links between structural and functional neuroscience findings. *Nature Machine Intelligence*.
- Yi et al. (2020). CLEVRER: Collision Events for Video Representation and Reasoning. *ICLR*.
- Liu et al. (2023). Seeing is believing: Brain-inspired modular training for mechanistic interpretability (BIMT).
- Yang et al. (2019). Task representations in neural networks trained to perform many cognitive tasks. *Nature Neuroscience*.
- 전체 목록: [docs/references.md](docs/references.md)
