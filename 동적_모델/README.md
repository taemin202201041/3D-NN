# 동적 모델 (좌표 학습)

정적 모델과 같은 코드에 `layout.py`만 다르다. 뉴런은 이웃 간격 1인 격자에서 출발하고 학습 중 좌표가 움직인다. 준비·실행·실험요인·결과 형식은 상위 [README](../README.md)에 있다.

```bash
python run.py --exp config/e00_smoke.json               # 점검
python run.py --exp config/e01_example_dynamic.json     # 예시 실험 (position·swap·relayout, seed 1-3)
```

- 입출력 노드 제한(`model.io=restricted`)과 군집 구조(`model.topology`)는 **출발 위치** 기준으로 정한다.
- 최종 좌표는 `results/coords/<run_id>.npy`, 평균 이동 거리·자리 교환 수는 JSON의 `model.layout`에 남는다.
