# Expert-free DMC CartPole friction adaptation

Frozen nominal policy와 하나의 online residual dynamics adapter만 사용합니다. regime label과 regime별 expert는 controller에 제공되지 않습니다. 모든 update는 transition을 관측한 다음 수행되어 다음 action부터 적용됩니다.

Holdout seeds: 12100--12131
AdEx gate validation seeds: 11100--11107

## 핵심 결과

- mild friction trigger rate는 AdEx-TTT 100%, fixed-threshold TTT 0%였습니다.
- high friction trigger delay는 AdEx-TTT 72.8 step, threshold-TTT 95.8 step이었습니다.
- high friction update 수는 AdEx-TTT 36.1, threshold-TTT 37.4, always-TTT 250.0회였습니다.
- 고전적 sequential baseline의 high-friction update 수는 CUSUM-TTT 68.2, Page-Hinkley-TTT 37.1회였습니다. 따라서 AdEx의 우위 여부는 latency뿐 아니라 adapted SPE와 update budget을 함께 보고 판단해야 합니다.
- 모든 조건의 최대 failure rate는 0%였습니다. 따라서 이 friction-only 결과는 failure prevention이 아니라 fast/sparse transition adaptation 근거로만 해석해야 합니다.

| Controller | Segment | Regime | Reward | Angle RMSE | Failure | Base SPE | Adapted SPE | Updates | Trigger | Delay |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| Frozen | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.57 | 0.0 | 0.00 | - |
| Frozen | 2 | high_friction | 0.994 | 0.296 | 0.000 | 2.16 | 2.16 | 0.0 | 0.00 | - |
| Frozen | 3 | mild_friction | 0.999 | 0.604 | 0.000 | 0.67 | 0.67 | 0.0 | 0.00 | - |
| Frozen | 4 | nominal | 1.000 | 0.174 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| Always-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 200.0 | 0.00 | - |
| Always-TTT | 1 | mild_friction | 1.000 | 0.106 | 0.000 | 0.56 | 0.22 | 200.0 | 0.00 | - |
| Always-TTT | 2 | high_friction | 0.994 | 0.273 | 0.000 | 2.30 | 0.22 | 250.0 | 0.00 | - |
| Always-TTT | 3 | mild_friction | 0.999 | 0.304 | 0.000 | 0.64 | 0.16 | 175.0 | 0.00 | - |
| Always-TTT | 4 | nominal | 1.000 | 0.099 | 0.000 | 0.12 | 0.14 | 175.0 | 0.00 | - |
| Threshold-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| Threshold-TTT | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.57 | 0.0 | 0.00 | - |
| Threshold-TTT | 2 | high_friction | 0.994 | 0.285 | 0.000 | 2.16 | 0.82 | 37.4 | 1.00 | 95.8 |
| Threshold-TTT | 3 | mild_friction | 0.999 | 0.601 | 0.000 | 0.67 | 0.55 | 5.9 | 0.31 | 7.7 |
| Threshold-TTT | 4 | nominal | 1.000 | 0.175 | 0.000 | 0.12 | 0.42 | 0.0 | 0.00 | - |
| CUSUM-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| CUSUM-TTT | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.30 | 19.0 | 1.00 | 62.5 |
| CUSUM-TTT | 2 | high_friction | 0.994 | 0.264 | 0.000 | 2.16 | 0.39 | 68.2 | 1.00 | 72.6 |
| CUSUM-TTT | 3 | mild_friction | 0.999 | 0.586 | 0.000 | 0.67 | 0.29 | 16.7 | 0.69 | 36.2 |
| CUSUM-TTT | 4 | nominal | 1.000 | 0.183 | 0.000 | 0.12 | 0.18 | 0.0 | 0.00 | - |
| Page-Hinkley-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| Page-Hinkley-TTT | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.42 | 19.0 | 1.00 | 49.4 |
| Page-Hinkley-TTT | 2 | high_friction | 0.994 | 0.285 | 0.000 | 2.16 | 0.54 | 37.1 | 1.00 | 75.6 |
| Page-Hinkley-TTT | 3 | mild_friction | 0.999 | 0.601 | 0.000 | 0.67 | 0.33 | 14.6 | 0.69 | 96.7 |
| Page-Hinkley-TTT | 4 | nominal | 1.000 | 0.179 | 0.000 | 0.12 | 0.18 | 0.0 | 0.00 | - |
| AdEx-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| AdEx-TTT | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.42 | 19.0 | 1.00 | 49.6 |
| AdEx-TTT | 2 | high_friction | 0.994 | 0.296 | 0.000 | 2.15 | 0.67 | 36.1 | 1.00 | 72.8 |
| AdEx-TTT | 3 | mild_friction | 0.999 | 0.591 | 0.000 | 0.67 | 0.32 | 1.9 | 0.09 | 0.0 |
| AdEx-TTT | 4 | nominal | 1.000 | 0.173 | 0.000 | 0.12 | 0.20 | 0.0 | 0.00 | - |
| Bayes-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 200.0 | 0.00 | - |
| Bayes-TTT | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.21 | 200.0 | 0.00 | - |
| Bayes-TTT | 2 | high_friction | 0.995 | 0.330 | 0.000 | 2.07 | 0.19 | 250.0 | 0.00 | - |
| Bayes-TTT | 3 | mild_friction | 0.999 | 0.450 | 0.000 | 0.66 | 0.17 | 175.0 | 0.00 | - |
| Bayes-TTT | 4 | nominal | 1.000 | 0.114 | 0.000 | 0.12 | 0.14 | 175.0 | 0.00 | - |
| AdEx+Bayes-TTT | 0 | nominal | 0.999 | 0.427 | 0.000 | 0.12 | 0.12 | 0.0 | 0.00 | - |
| AdEx+Bayes-TTT | 1 | mild_friction | 1.000 | 0.098 | 0.000 | 0.57 | 0.42 | 19.0 | 1.00 | 49.6 |
| AdEx+Bayes-TTT | 2 | high_friction | 0.994 | 0.295 | 0.000 | 2.14 | 0.66 | 36.0 | 1.00 | 72.7 |
| AdEx+Bayes-TTT | 3 | mild_friction | 0.999 | 0.491 | 0.000 | 0.66 | 0.28 | 2.0 | 0.09 | 67.3 |
| AdEx+Bayes-TTT | 4 | nominal | 1.000 | 0.182 | 0.000 | 0.12 | 0.20 | 0.0 | 0.00 | - |

이 첫 구현은 linear residual system identification + LQR correction을 쓰는 구조 검증입니다. 최종 multi-task 결과에서는 동일 actor/adapter architecture와 matched update budget을 사용해야 합니다.
