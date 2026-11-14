# 코드 사용법 (src)

> 연구 개요는 저장소 맨 위 [README](../README.md)에 있다. 이 문서는 코드를 준비·실행하는 방법만 다룬다.

CLEVRER의 주석·질문을 입력으로 받아 공간 배치 RNN(seRNN)을 학습하고, 답을 채점하고, 결과를 **JSON(실행 1회) + JSONL(누적 기록)**으로 남기는 코드다. 실험요인은 모두 **초기값**만 들어 있다. 각자 맡은 요인을 실험 파일에서 바꿔 가며 돌리면 된다.

| 폴더 | 누가 쓰나 | 좌표 |
|---|---|---|
| [정적_모델/](정적_모델/) | 정적 실험요인 담당 | 이웃 간격 1인 격자에 고정 |
| [동적_모델/](동적_모델/) | 동적 실험요인 담당 | 같은 격자에서 출발해 학습 중 움직임 |

두 폴더는 `layout.py`(좌표)와 `config/`만 다르고, 나머지 코드는 같다.

## 1. 준비

```bash
pip install -r requirements.txt        # 저장소 맨 위에서 실행. TensorFlow 2.18, Keras 3, numpy, scipy
```

`정적_모델/config/base.json`과 `동적_모델/config/base.json`의 `paths`를 각자 데이터 위치에 맞게 고친다.

```json
"paths": {
  "clevrer_root": "../data/clevrer",   // CLEVRER 폴더. 모델 폴더 기준 상대 경로(기본값은 src/data/clevrer) 또는 절대 경로.
                                       // 저장소 맨 위 local/에 두려면 "../../local/clevrer"
  "questions_dir": "questions",        // clevrer_root 아래 train.json·validation.json이 있는 폴더
  "annotations_dir": "annotations",    // clevrer_root 아래 annotation_00000-01000/ … annotation_14000-15000/ 이 있는 폴더
  "cache_dir": "cache",                // 입력 캐시(처음 실행 때 약 2분 걸려 자동 생성, 약 170MB)
  "results_dir": "results"             // 결과 JSON·JSONL이 쌓이는 곳
}
```

필요한 데이터는 공식 train(영상 0–9999)과 validation(영상 10000–14999)의 **질문 파일 2개**(`train.json`, `validation.json`)와 **주석 폴더 15개**다. 기준 분할은 영상 0–2999만 쓰지만, 캐시는 다른 분할로 바꿔 쓸 수 있도록 전체로 한 번 만든다. 영상(mp4)은 쓰지 않는다. 경로가 틀리면 빠진 파일 목록을 보여 주며 멈춘다.

## 2. 실행

```bash
cd 정적_모델                                          # 또는 동적_모델
python run.py --exp config/e00_smoke.json             # 점검(장면 2%, 2 epoch, 1-2분). 'done in'이 나오면 정상
python run.py --exp config/e01_example_static.json --dry-run   # 돌릴 실행 목록만 보기
python run.py --exp config/e01_example_static.json    # 실험 실행 (끝난 실행은 건너뜀)
bash run_queue.sh config/a.json config/b.json         # 여러 실험을 차례로. 실행마다 새 프로세스(오래 돌면 느려지는 문제 방지)
python run.py --set layout.dim=2 --name d2_test       # 기준 설정에서 값만 바꿔 1회
python run.py --overview                              # results/RESULTS.md 다시 만들기
```

- **실험 파일** (`config/*.json`): `set`은 모든 실행에 적용할 값, `variants`는 비교할 조건 목록, `seeds`는 seed 목록이다. 조건 × seed 수만큼 실행된다. 예시: `config/e01_example_*.json`.
- **값 바꾸는 법:** 점(.)으로 이어진 키를 쓴다. 예: `"model.activation": "tanh"`, `"layout.dynamic.method": "swap"`.
- **소요 시간:** 기준 분할(학습 영상 2,000개)에서 CPU 6코어 기준 60 epoch 1회 몇 분 수준(정확한 값은 첫 실행 JSON의 `seconds`).
- **GPU(Colab 등):** 그대로 돈다. 공간 벌점의 행렬 지수 때문에 XLA 컴파일은 꺼 두었다(`jit_compile=False`).

## 3. 모델 (초기값)

| 단계 | 내용 |
|---|---|
| 입력 ① 영상 | 영상당 25 frame 균등 추출. frame마다 물체 6칸 × 특징 37개(위치·속도·회전·각속도, 화면 안 여부, 충돌 여부·상대·위치, 존재, 색·재질·모양). **CLEVRER 주석 = 이미지 정제 결과로 가정**한다. 실제 영상을 쓰려면 `perception.py`의 `ImagePerception.perceive()`만 채우면 된다 |
| 입력 ② 질문 | 풀이 단계(program) 단어 개수 98칸. 첫 frame부터 매 step 함께 넣음 |
| 순환층 | 뉴런 100개, ReLU, 방향 있는 엣지, **처음엔 모든 노드 완전연결**(10,000개, 자기연결 포함), orthogonal 초기화, 입력 잡음 0.05 |
| 배치 | 3D `5×5×4`(또는 2D `10×10`), 이웃 간격 1, 거리는 평균 1로 정규화 |
| 공간 벌점 | γ Σ\|W\|·D·C (C는 ε 안정화), γ = 0.03 |
| 출력 | 답 23칸 중 하나(서술형 21종 + 객관식용 맞다/틀리다 2칸. 서술형만 쓰면 뒤 2칸은 정답으로 나오지 않음) |
| 학습 | Adam 1e-3, clipnorm 1.0, batch 256, 60 epoch, 검증 최고 epoch 선택 |
| 분할 | 영상 단위로 학습 0–1999(서술형 질문 21,994개), 검증 2000–2499(5,498개, epoch 선택), 평가 2500–2999(5,498개, 매 실행 채점) |
| 질문 | 서술형만(개수·존재·색·모양·재질, 정답 21종). 다른 유형을 쓰려면 `data.question_types`에 추가 |

## 4. 실험요인 (JSON 키 · 초기값 · 바꿔 볼 수 있는 값)

### 공통 (두 폴더 모두)

| 요인 | JSON 키 | 초기값 | 바꿀 수 있는 값 |
|---|---|---|---|
| 공간 차원 | `layout.dim` | 3 | 2, 3 |
| 배치 형식 | `layout.kind` | grid | grid, random, cluster |
| 거리 정규화 | `layout.distance_norm` | mean1 | mean1, none(실제 거리) |
| 공간 벌점 세기 | `reg.gamma` | 0.03 | 0 이상 (예: 0, 0.01, 0.1) |
| 공간 벌점 형태 | `reg.form` | dc | dc(거리×통신량), c(통신량만), d(거리만), l1, none |
| 연결 구조 | `model.topology` | full | full, gateway, bridges (`model.topology_cfg`: clusters 4, gateways 2, bridges 1) |
| 자기연결만 | `model.autapse_only` | false | true(뉴런 간 연결 금지, 대조용) |
| 입출력 노드 | `model.io` | all | all, restricted(반대 면 25개씩) |
| 활성화 함수 | `model.activation` | relu | relu, tanh, softplus 등 Keras 활성화 이름 |
| 과거 정보 반영 | `model.lags`, `model.leak_alpha` | 1, null | lag 2·3, α 0–1 |
| 답 후보 범위 | `model.answer_mask` | false | true(질문 유형에 맞는 답만) |
| epoch | `train.epochs` | 60 | 정수 |
| 배치 크기 | `train.batch` | 256 | 정수 |
| 가지치기 | `prune.method`, `prune.keep_ratio`, `prune.retrain_epochs`, `prune.from_run` | none, 1.0, 0, null | magnitude, random, set / 0–1 / 재학습 epoch / 출발 가중치(`match:<실험명>` = 같은 seed·차원의 dense 실행) |
| seed | `seed` 또는 실험 파일 `seeds` | 1 | 정수 |

### 동적 모델 전용 (`layout.dynamic.*`)

| 요인 | JSON 키 | 초기값 | 바꿀 수 있는 값 |
|---|---|---|---|
| 좌표 이동 방식 | `layout.dynamic.method` | position | position(좌표 학습), swap(관련 큰 노드끼리 자리 교환), both, relayout(조금 학습 → 한 번 재배치 → 고정) |
| 좌표 학습률 | `layout.dynamic.coord_lr` | 0.01 | 0보다 큰 값 |
| 이동 시작 epoch | `layout.dynamic.open_epoch` | 10 | 1 이상 (relayout은 이 epoch 끝에 재배치) |
| 반발 세기 · 거리 | `layout.dynamic.repulsion`, `min_dist` | 0.01, 0.5 | 뉴런이 한 점으로 뭉치지 않게 |
| epoch당 자리 교환 수 | `layout.dynamic.swaps_per_epoch` | 10 | 정수 |

## 5. 결과

| 파일 | 내용 |
|---|---|
| `results/runs/<run_id>.json` | 실행 1회 전체: 설정, 기준과 달라진 값(`changed`), 데이터, 모델, 손실(과제·벌점, 표본별 중앙값), 정확도(전체·유형별·문제 단위·하위 유형), 구조(엣지 수, 배선 비용, 모듈성 등), epoch별 기록 |
| `results/ledger.jsonl` | 모든 실행이 한 줄씩 쌓인다. 지우지 않는다 |
| `results/RESULTS.md` | 실행별 표 + 조건별 seed 평균 표 |
| `results/weights/` | 고른 epoch의 가중치. 동적 모델은 `results/coords/`에 최종 좌표도 저장 |

- `run_id` = 실험명 + 조건 이름 + seed + 설정 해시다. 같은 설정이면 어느 컴퓨터에서 돌려도 같은 `run_id`가 된다.
- **결과 공유:** `results/` 폴더(또는 `ledger.jsonl`과 `runs/`)를 압축해서 보낸다. 받은 쪽은 `python merge_results.py <zip 또는 폴더>`로 합친다.

## 6. 주의

- 학습이 길어지면 ReLU 순환층의 일부 표본에서 평균 손실이 폭주할 수 있다. 정확도에는 영향이 거의 없으니, 손실은 `metrics.loss.per_sample.median`으로 비교한다.
- 평가 데이터는 매 실행 채점하지만, epoch 선택은 검증(2000–2499)으로만 한다.
