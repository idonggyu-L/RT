# Four-task DMC transition adaptation

Regime label과 regime별 expert 없이 causal online update만 사용했습니다.

Performance는 세 hidden-shift 구간 평균 DMC reward, Success는 reward >= 0.80, Recognition은 첫 detector event, Recovery는 15-step rolling reward가 threshold로 복귀한 시점입니다.

## cartpole_balance

| Controller | Performance | Success | Detection | Recognition (step) | Recognition (s) | Recovery (step) | Updates/shift | Adapted SPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.821 | 75.9% | - | - | - | 50.0 | 0.0 | 2.604 |
| Always-TTT | 0.960 | 85.1% | - | - | - | 27.8 | 150.0 | 1.421 |
| Threshold-TTT | 0.981 | 98.6% | 33.3% | 28.7 | 0.287 | 4.2 | 50.8 | 0.556 |
| CUSUM-TTT | 0.969 | 96.9% | 33.3% | 29.1 | 0.291 | 16.7 | 51.5 | 0.705 |
| Page-Hinkley-TTT | 0.861 | 79.4% | 33.3% | 25.7 | 0.257 | 42.2 | 40.2 | 0.844 |
| AdEx-TTT | 0.848 | 80.0% | 33.3% | 23.6 | 0.236 | 44.6 | 17.9 | 1.727 |
| Bayes-TTT | 0.849 | 80.2% | 0.0% | - | - | 50.0 | 150.0 | 0.352 |
| AdEx+Bayes-TTT | 0.880 | 84.7% | 33.3% | 23.6 | 0.236 | 50.0 | 17.3 | 1.130 |

## point_mass_easy

| Controller | Performance | Success | Detection | Recognition (step) | Recognition (s) | Recovery (step) | Updates/shift | Adapted SPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.889 | 85.8% | - | - | - | 28.9 | 0.0 | 1.452 |
| Always-TTT | 0.654 | 64.7% | - | - | - | 60.7 | 150.0 | 0.985 |
| Threshold-TTT | 0.832 | 82.9% | 91.7% | 30.3 | 0.607 | 40.3 | 59.5 | 1.213 |
| CUSUM-TTT | 0.725 | 74.2% | 100.0% | 5.9 | 0.119 | 56.7 | 145.8 | 0.991 |
| Page-Hinkley-TTT | 0.782 | 78.4% | 97.2% | 10.7 | 0.215 | 38.4 | 71.8 | 1.168 |
| AdEx-TTT | 0.883 | 86.5% | 100.0% | 57.2 | 1.144 | 36.2 | 36.7 | 1.321 |
| Bayes-TTT | 0.726 | 69.7% | 33.3% | 118.9 | 2.378 | 40.6 | 150.0 | 0.953 |
| AdEx+Bayes-TTT | 0.736 | 71.4% | 100.0% | 39.4 | 0.789 | 58.0 | 38.0 | 1.591 |

## reacher_easy

| Controller | Performance | Success | Detection | Recognition (step) | Recognition (s) | Recovery (step) | Updates/shift | Adapted SPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.692 | 69.2% | - | - | - | 58.8 | 0.0 | 17.032 |
| Always-TTT | 0.721 | 72.1% | - | - | - | 52.1 | 150.0 | 13.937 |
| Threshold-TTT | 0.744 | 74.4% | 52.8% | 10.4 | 0.208 | 51.9 | 92.2 | 11.644 |
| CUSUM-TTT | 0.725 | 72.5% | 77.8% | 11.7 | 0.234 | 55.4 | 115.7 | 11.318 |
| Page-Hinkley-TTT | 0.709 | 70.9% | 83.3% | 18.1 | 0.362 | 57.4 | 50.0 | 13.021 |
| AdEx-TTT | 0.696 | 69.6% | 77.8% | 30.0 | 0.600 | 57.6 | 26.4 | 14.189 |
| Bayes-TTT | 0.700 | 70.0% | 19.4% | 108.7 | 2.174 | 58.6 | 150.0 | 13.711 |
| AdEx+Bayes-TTT | 0.714 | 71.4% | 77.8% | 33.7 | 0.674 | 53.2 | 26.4 | 12.844 |

## reacher_hard

| Controller | Performance | Success | Detection | Recognition (step) | Recognition (s) | Recovery (step) | Updates/shift | Adapted SPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.586 | 58.6% | - | - | - | 72.2 | 0.0 | 17.032 |
| Always-TTT | 0.638 | 63.8% | - | - | - | 63.9 | 150.0 | 13.937 |
| Threshold-TTT | 0.645 | 64.5% | 52.8% | 10.4 | 0.208 | 64.2 | 92.2 | 11.644 |
| CUSUM-TTT | 0.653 | 65.3% | 77.8% | 11.7 | 0.234 | 62.5 | 115.7 | 11.318 |
| Page-Hinkley-TTT | 0.604 | 60.4% | 83.3% | 18.1 | 0.362 | 65.8 | 50.0 | 13.021 |
| AdEx-TTT | 0.598 | 59.8% | 77.8% | 30.0 | 0.600 | 69.8 | 26.4 | 14.189 |
| Bayes-TTT | 0.634 | 63.4% | 19.4% | 108.7 | 2.174 | 66.8 | 150.0 | 13.711 |
| AdEx+Bayes-TTT | 0.647 | 64.7% | 77.8% | 33.7 | 0.674 | 63.2 | 26.4 | 12.844 |

