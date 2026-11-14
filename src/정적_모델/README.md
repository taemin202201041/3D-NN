# 정적 모델 (좌표 고정)

뉴런 좌표를 이웃 간격 1인 격자에 고정하고 실험한다. 준비·실행·실험요인·결과 형식은 상위 [README](../README.md)에 있다.

```bash
python run.py --exp config/e00_smoke.json              # 점검
python run.py --exp config/e01_example_static.json     # 예시 실험 (3D 대 2D, seed 1-3)
```

새 실험은 `config/e01_example_static.json`을 복사해 `experiment` 이름과 `variants`만 바꾼다.
