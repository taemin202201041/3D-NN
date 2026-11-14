# 참고 문헌

원문 PDF는 저작권 때문에 저장소에 넣지 않는다. 아래 링크에서 받는다.

## 기준 모델·데이터

| 문헌 | 참고한 내용 |
|---|---|
| Achterberg, Akarca, Strouse, Duncan & Astle (2023). Spatially-embedded recurrent neural networks reveal widespread links between structural and functional neuroscience findings. *Nature Machine Intelligence* 5, 1369–1381. https://www.nature.com/articles/s42256-023-00748-9 | seRNN 구조, 거리 × 통신량 벌점, 3D `5×5×4` 격자 |
| Yi et al. (2020). CLEVRER: Collision Events for Video Representation and Reasoning. *ICLR 2020*. arXiv:1910.01442 | 데이터셋, 질문 유형, 평가 방식 |

## 공간 제약 순환 신경망

| 문헌 | 참고한 내용 |
|---|---|
| Liu, Khona, Fiete & Tegmark (2023). Growing Brains: Co-emergence of Anatomical and Functional Modularity in Recurrent Neural Networks. arXiv:2310.07711 | 2D 격자에서 거리 비용 + 뉴런 자리 바꾸기로 모듈 형성 |
| Liu, Gan & Tegmark (2023). Seeing is Believing: Brain-Inspired Modular Training for Mechanistic Interpretability. arXiv:2305.08746 | 뉴런 자리 바꾸기(BIMT) 방법 |
| Shakiba et al. (2026). Harnessing cortical geometry, wiring, and function as inductive biases for recurrent neural networks. arXiv:2606.14975 | 실제 피질 좌표·연결을 RNN에 넣은 선례 |
| Wu et al. (2026). Task-structured modularity emerges in artificial networks and aligns with brain architecture. *Nature Machine Intelligence* 8 | 다중과제 학습과 모듈 구조 |
| Khona, Chandra, Ma & Fiete (2023). Winning the Lottery with Neural Connectivity Constraints. *Neural Computation* 35(11) | 공간 제약 희소 RNN과 다중 인지과제 |
| Aslan & Nitschke (2025). Paying the Price for Reach. *ALIFE 2025* | 노드 수와 통신량 가중 벌점의 영향 |

## 차원 비교·다중과제

| 문헌 | 참고한 내용 |
|---|---|
| Yang et al. (2019). Task representations in neural networks trained to perform many cognitive tasks. *Nature Neuroscience* 22(2), 297–306 | 다중과제 RNN |
| Mészáros, Knight, Akarca & Nowotny (2025). Space as Time Through Neuron Position Learning. arXiv:2511.01632 | 뉴런 위치 학습, 2·3·4차원 비교 |
| Landsmeer et al. (2025). arXiv:2512.10011 | 위치 학습 spiking 망의 차원별 정확도 |
| Vasilache et al. (2025). *ICANN 2025* | 0D–3D 공간 spiking 제어기 비교 |
| Bassett et al. (2010). Efficient physical embedding of topologically complex information processing networks in brains and computer circuits. *PLoS Computational Biology* 6(4), e1000748 | 신경계 연결 구조의 위상 차원 |
