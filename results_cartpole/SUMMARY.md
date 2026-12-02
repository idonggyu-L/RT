# Non-stationary CartPole online adaptation

64개 holdout 공통-noise episode에서 fixed, uniform-mixture, adaptive HMM, AdEx-gated HMM, oracle controller를 비교했습니다. HMM은 현재 transition을 관측한 뒤 posterior를 갱신하므로, 그 정보는 다음 action부터만 사용됩니다.

## Switch-window 결과

| Model | New regime | Failure rate | Angle RMSE (deg) | Recovery (steps) | Detection success | Detection (steps) |
|---|---|---:|---:|---:|---:|---:|
| Fixed nominal | long_heavy | 0.000 | 0.16 | 15.9 | - | - |
| Fixed nominal | short_light | 0.000 | 1.09 | 39.3 | - | - |
| Fixed nominal | reversed_actuator | 1.000 | 13.17 | - | - | - |
| Uniform mixture | long_heavy | 0.000 | 0.28 | 18.2 | - | - |
| Uniform mixture | short_light | 0.000 | 0.26 | 7.3 | - | - |
| Uniform mixture | reversed_actuator | 1.000 | 12.09 | - | - | - |
| Adaptive HMM | long_heavy | 0.000 | 0.09 | 11.9 | 0.922 | 22.3 |
| Adaptive HMM | short_light | 0.000 | 0.31 | 8.5 | 1.000 | 0.9 |
| Adaptive HMM | reversed_actuator | 0.000 | 0.17 | 11.6 | 1.000 | 2.7 |
| AdEx-gated HMM | long_heavy | 0.000 | 0.10 | 11.5 | 0.953 | 19.0 |
| AdEx-gated HMM | short_light | 0.000 | 0.32 | 9.4 | 1.000 | 1.1 |
| AdEx-gated HMM | reversed_actuator | 0.000 | 0.15 | 10.4 | 1.000 | 2.6 |
| Oracle | long_heavy | 0.000 | 0.06 | 12.9 | - | - |
| Oracle | short_light | 0.000 | 0.14 | 1.0 | - | - |
| Oracle | reversed_actuator | 0.000 | 0.08 | 10.1 | - | - |

## Filter 진단

| Model | Regime accuracy | Stationary false classification | AdEx events/episode | False events/1,000 steps |
|---|---:|---:|---:|---:|
| Adaptive HMM | 0.951 | 0.012 | 0.00 | 0.00 |
| AdEx-gated HMM | 0.960 | 0.012 | 5.00 | 3.81 |

## AdEx gate paired bootstrap

차이는 각 episode를 짝지어 계산했으며, 모든 행에서 양수이면 AdEx gate가 좋은 방향이 되도록 부호를 맞췄습니다. Detection latency는 두 filter가 모두 검출한 episode만 비교합니다.

| Metric | Regime | N | Mean difference | 95% CI | P(positive) |
|---|---|---:|---:|---:|---:|
| detection_success | long_heavy | 64 | 0.0312 | [0.0000, 0.0781] | 0.874 |
| detection_steps | long_heavy | 59 | 4.1017 | [2.2030, 6.2712] | 1.000 |
| angle_RMSE_deg | long_heavy | 64 | -0.0107 | [-0.0412, 0.0058] | 0.314 |
| detection_success | short_light | 64 | 0.0000 | [0.0000, 0.0000] | 0.000 |
| detection_steps | short_light | 64 | -0.2344 | [-0.5473, 0.0469] | 0.057 |
| angle_RMSE_deg | short_light | 64 | -0.0054 | [-0.0195, 0.0078] | 0.218 |
| detection_success | reversed_actuator | 64 | 0.0000 | [0.0000, 0.0000] | 0.000 |
| detection_steps | reversed_actuator | 64 | 0.1250 | [-0.0473, 0.3438] | 0.887 |
| angle_RMSE_deg | reversed_actuator | 64 | 0.0173 | [0.0006, 0.0462] | 0.987 |
| overall_regime_accuracy | all | 64 | 0.0089 | [0.0043, 0.0141] | 1.000 |
| stationary_false_classification_rate | all | 64 | -0.0003 | [-0.0013, 0.0009] | 0.276 |

## 해석

- 각 switch에는 모든 controller에 동일한 작은 외력 impulse가 적용됩니다.
- `long_heavy`와 `short_light`는 물리 파라미터 변화, `reversed_actuator`는 controller 재선택이 필수적인 actuator fault입니다.
- Detection success는 100-step window 안에서 새 regime posterior가 임계값을 연속으로 넘긴 비율입니다. Detection latency는 성공한 episode의 조건부 평균이며 adaptive controller에만 정의됩니다.
- Oracle은 regime label을 직접 받는 상한선이고 adaptive controller에는 label이나 switch 시점이 제공되지 않습니다.
- AdEx gate는 transition surprise를 빠른 `v`에 누적하고 threshold event 뒤 HMM self-transition을 잠시 낮춥니다. 느린 `w` 증가는 같은 교란에 대한 반복 event를 억제합니다.
- Holdout에서 AdEx gate는 `long_heavy` paired detection latency를 평균 4.10 step 줄였고, overall regime accuracy를 0.89%p 높였습니다. Stationary 오분류 차이의 신뢰구간은 0을 포함합니다.

## 제한점

- Adaptive HMM에는 후보 dynamics model과 각 regime의 LQR expert가 미리 주어집니다. 따라서 이 실험은 unknown dynamics의 zero-shot 학습이 아니라 online regime identification과 controller switching을 검증합니다.
- 평형 근처에서는 dynamics 차이를 식별할 입력이 작습니다. 이 때문에 `long_heavy` 검출은 다른 두 regime보다 느리며, 필요하면 작은 probing action이나 active system identification을 추가해야 합니다.
- AdEx hyperparameter는 별도 seed에서 선택했고 최종 수치는 겹치지 않는 holdout seed에서 계산했지만, dynamics scenario 자체는 동일합니다. 새로운 switch 유형에 대한 외부 검증은 아직 필요합니다.
