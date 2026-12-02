# Fast adaptation to transition-kernel shifts

64개의 완전 분리된 holdout episode에서 CEM policy-search RL을 학습·평가했습니다. 모든 평가 controller는 동일 noise와 초기조건을 사용하며, adaptive controller의 transition 관측은 다음 action부터만 반영됩니다.

## 핵심 결과

- `transition_only/reversed_actuator`에서 Frozen RL 100%, Domain-randomized RL 100%, reversal을 학습에서 본 All-regime RL도 100% 실패했습니다. AdEx-HMM-RL은 0% 실패했습니다.
- 애매한 `long_heavy` 전이의 평균 검출은 fixed-hazard HMM 33.8 step, AdEx-HMM 31.9 step입니다.
- 그 대가로 전이가 없는 impulse-only 오분류는 0.73%에서 1.50%로 늘었습니다. AdEx gate는 무조건적 우위가 아니라 빠른 hazard opening과 오탐 사이의 trade-off입니다.
- 따라서 가장 강한 결론은 AdEx 자체의 보편적 우위가 아니라, 상반된 transition mode에서 causal latent-mode inference가 stationary RL의 실패를 피한다는 것입니다.

## 전체 결과

| Scenario | Model | Regime | Failure | Return/100 | Angle RMSE | Detection | False-mode |
|---|---|---|---:|---:|---:|---:|---:|
| transition_only | Frozen nominal RL | long_heavy | 0.000 | 100.0 | 0.31 | - | - |
| transition_only | Frozen nominal RL | short_light | 0.016 | 96.4 | 1.80 | - | - |
| transition_only | Frozen nominal RL | reversed_actuator | 1.000 | 5.6 | 13.02 | - | - |
| transition_only | Domain-randomized RL | long_heavy | 0.000 | 100.0 | 0.10 | - | - |
| transition_only | Domain-randomized RL | short_light | 0.000 | 98.6 | 0.53 | - | - |
| transition_only | Domain-randomized RL | reversed_actuator | 1.000 | 5.8 | 13.06 | - | - |
| transition_only | All-regime robust RL | long_heavy | 0.000 | 100.0 | 0.13 | - | - |
| transition_only | All-regime robust RL | short_light | 0.000 | 100.0 | 0.08 | - | - |
| transition_only | All-regime robust RL | reversed_actuator | 1.000 | 13.9 | 12.53 | - | - |
| transition_only | Adaptive HMM-RL | long_heavy | 0.000 | 100.0 | 0.07 | 33.8 | 0.273 |
| transition_only | Adaptive HMM-RL | short_light | 0.000 | 100.0 | 0.12 | 1.9 | 0.074 |
| transition_only | Adaptive HMM-RL | reversed_actuator | 0.000 | 100.0 | 0.13 | 4.7 | 0.029 |
| transition_only | AdEx-HMM-RL | long_heavy | 0.000 | 100.0 | 0.07 | 31.9 | 0.258 |
| transition_only | AdEx-HMM-RL | short_light | 0.000 | 100.0 | 0.13 | 3.4 | 0.088 |
| transition_only | AdEx-HMM-RL | reversed_actuator | 0.000 | 100.0 | 0.15 | 4.8 | 0.032 |
| transition_only | Oracle RL | long_heavy | 0.000 | 100.0 | 0.05 | - | - |
| transition_only | Oracle RL | short_light | 0.000 | 100.0 | 0.07 | - | - |
| transition_only | Oracle RL | reversed_actuator | 0.000 | 100.0 | 0.07 | - | - |
| impulse_only | Frozen nominal RL | nominal | 0.000 | 100.0 | 0.05 | - | - |
| impulse_only | Domain-randomized RL | nominal | 0.000 | 100.0 | 0.05 | - | - |
| impulse_only | All-regime robust RL | nominal | 0.000 | 100.0 | 0.08 | - | - |
| impulse_only | Adaptive HMM-RL | nominal | 0.000 | 100.0 | 0.06 | - | 0.007 |
| impulse_only | AdEx-HMM-RL | nominal | 0.000 | 100.0 | 0.07 | - | 0.015 |
| impulse_only | Oracle RL | nominal | 0.000 | 100.0 | 0.05 | - | - |
| transition_and_impulse | Frozen nominal RL | long_heavy | 0.000 | 99.9 | 0.51 | - | - |
| transition_and_impulse | Frozen nominal RL | short_light | 0.078 | 88.5 | 3.37 | - | - |
| transition_and_impulse | Frozen nominal RL | reversed_actuator | 1.000 | 5.2 | 12.94 | - | - |
| transition_and_impulse | Domain-randomized RL | long_heavy | 0.000 | 100.0 | 0.13 | - | - |
| transition_and_impulse | Domain-randomized RL | short_light | 0.000 | 98.5 | 0.54 | - | - |
| transition_and_impulse | Domain-randomized RL | reversed_actuator | 1.000 | 5.5 | 13.05 | - | - |
| transition_and_impulse | All-regime robust RL | long_heavy | 0.000 | 100.0 | 0.16 | - | - |
| transition_and_impulse | All-regime robust RL | short_light | 0.000 | 100.0 | 0.09 | - | - |
| transition_and_impulse | All-regime robust RL | reversed_actuator | 1.000 | 11.9 | 12.73 | - | - |
| transition_and_impulse | Adaptive HMM-RL | long_heavy | 0.000 | 100.0 | 0.10 | 17.6 | 0.149 |
| transition_and_impulse | Adaptive HMM-RL | short_light | 0.000 | 100.0 | 0.21 | 0.9 | 0.064 |
| transition_and_impulse | Adaptive HMM-RL | reversed_actuator | 0.000 | 100.0 | 0.15 | 3.8 | 0.027 |
| transition_and_impulse | AdEx-HMM-RL | long_heavy | 0.000 | 100.0 | 0.10 | 15.1 | 0.133 |
| transition_and_impulse | AdEx-HMM-RL | short_light | 0.000 | 100.0 | 0.22 | 1.0 | 0.076 |
| transition_and_impulse | AdEx-HMM-RL | reversed_actuator | 0.000 | 100.0 | 0.15 | 3.3 | 0.020 |
| transition_and_impulse | Oracle RL | long_heavy | 0.000 | 100.0 | 0.06 | - | - |
| transition_and_impulse | Oracle RL | short_light | 0.000 | 100.0 | 0.10 | - | - |
| transition_and_impulse | Oracle RL | reversed_actuator | 0.000 | 100.0 | 0.07 | - | - |

## 실험 논리

- `transition_only`: 외력 impulse 없이 transition kernel만 바뀝니다. 주 실험입니다.
- `impulse_only`: transition은 nominal로 유지하고 같은 impulse만 줍니다. change detector의 특이도 대조군입니다.
- `transition_and_impulse`: 기존 설정과 같은 복합 조건입니다.
- Frozen/Domain-randomized/All-regime RL은 episode 중 파라미터가 고정된 stationary policy입니다.
- HMM-RL과 AdEx-HMM-RL은 같은 regime별 RL expert와 같은 likelihood를 사용하고, AdEx gate 유무만 다릅니다.
- Oracle RL은 실제 regime label을 받는 상한선입니다.
- AdEx gate는 validation seed 5100--5107에서 `long_heavy` 검출 지연, impulse-only false-mode, event 수를 함께 최소화해 선택했고, 최종 평가 seed 6200--6263은 tuning에 사용하지 않았습니다.

## 해석 시 주의

- 이 결과가 뒷받침하는 주장은 ‘모든 기존 RL이 실패한다’가 아니라, observation만으로 구분할 수 없는 transition mode에서 고정 stationary policy가 빠른 재식별 없이 실패할 수 있다는 것입니다.
- Domain randomization은 양의 actuator gain 범위로 학습했고 polarity reversal은 holdout fault입니다. All-regime robust RL은 reversal까지 보았지만 하나의 memoryless policy로 상반된 action mapping을 동시에 표현할 수 없습니다.
- Adaptive 방법은 후보 dynamics와 regime별 expert를 사전에 알고 있습니다. 따라서 zero-shot dynamics learning이 아니라 online latent transition inference 실험입니다.

## 학습된 policy weight

- `expert_0`: [-1.8342, -2.7686, -21.6103, -3.3313]
- `expert_1`: [-1.7863, -2.9363, -28.662, -7.2505]
- `expert_2`: [-1.651, -2.4818, -16.4139, -1.4522]
- `expert_3`: [2.2179, 3.4372, 25.4335, 4.2336]
- `domain_randomized`: [-1.4063, -1.7235, -20.759, -2.9877]
- `all_regime`: [-0.7311, -0.5318, -14.9534, -1.5396]

## AdEx vs fixed-hazard HMM paired bootstrap

양수는 항상 AdEx-HMM-RL 개선을 뜻합니다.

| Scenario | Regime | Metric | Mean improvement | 95% CI | P(positive) |
|---|---|---|---:|---:|---:|
| transition_only | long_heavy | return_100 | 0.0001 | [0.0001, 0.0002] | 1.000 |
| transition_only | long_heavy | angle_RMSE_deg | 0.0027 | [0.0015, 0.0040] | 1.000 |
| transition_only | long_heavy | false_mode_rate | 0.0148 | [-0.0005, 0.0284] | 0.969 |
| transition_only | long_heavy | detection_success | 0.0000 | [0.0000, 0.0000] | 0.000 |
| transition_only | long_heavy | detection_steps | 1.9180 | [0.6393, 3.5246] | 1.000 |
| transition_only | short_light | return_100 | -0.0011 | [-0.0023, -0.0001] | 0.018 |
| transition_only | short_light | angle_RMSE_deg | -0.0073 | [-0.0140, -0.0013] | 0.008 |
| transition_only | short_light | false_mode_rate | -0.0141 | [-0.0184, -0.0095] | 0.000 |
| transition_only | short_light | detection_success | 0.0000 | [0.0000, 0.0000] | 0.000 |
| transition_only | short_light | detection_steps | -1.4688 | [-2.1094, -0.8906] | 0.000 |
| transition_only | reversed_actuator | return_100 | -0.0018 | [-0.0033, -0.0005] | 0.004 |
| transition_only | reversed_actuator | angle_RMSE_deg | -0.0186 | [-0.0288, -0.0084] | 0.000 |
| transition_only | reversed_actuator | false_mode_rate | -0.0028 | [-0.0081, 0.0017] | 0.139 |
| transition_only | reversed_actuator | detection_success | 0.0000 | [0.0000, 0.0000] | 0.000 |
| transition_only | reversed_actuator | detection_steps | -0.1094 | [-0.9219, 0.5469] | 0.406 |
| impulse_only | nominal | return_100 | -0.0003 | [-0.0005, -0.0001] | 0.002 |
| impulse_only | nominal | angle_RMSE_deg | -0.0032 | [-0.0048, -0.0012] | 0.003 |
| impulse_only | nominal | false_mode_rate | -0.0077 | [-0.0102, -0.0055] | 0.000 |
| transition_and_impulse | long_heavy | return_100 | -0.0004 | [-0.0050, 0.0042] | 0.422 |
| transition_and_impulse | long_heavy | angle_RMSE_deg | 0.0009 | [-0.0189, 0.0189] | 0.560 |
| transition_and_impulse | long_heavy | false_mode_rate | 0.0158 | [-0.0097, 0.0358] | 0.907 |
| transition_and_impulse | long_heavy | detection_success | -0.0156 | [-0.0469, 0.0000] | 0.000 |
| transition_and_impulse | long_heavy | detection_steps | 1.3548 | [-0.2101, 2.9032] | 0.953 |
| transition_and_impulse | short_light | return_100 | -0.0017 | [-0.0041, 0.0005] | 0.067 |
| transition_and_impulse | short_light | angle_RMSE_deg | -0.0089 | [-0.0180, -0.0010] | 0.013 |
| transition_and_impulse | short_light | false_mode_rate | -0.0122 | [-0.0183, -0.0056] | 0.000 |
| transition_and_impulse | short_light | detection_success | 0.0000 | [0.0000, 0.0000] | 0.000 |
| transition_and_impulse | short_light | detection_steps | -0.1562 | [-0.5781, 0.1719] | 0.192 |
| transition_and_impulse | reversed_actuator | return_100 | -0.0002 | [-0.0015, 0.0010] | 0.351 |
| transition_and_impulse | reversed_actuator | angle_RMSE_deg | 0.0003 | [-0.0100, 0.0105] | 0.532 |
| transition_and_impulse | reversed_actuator | false_mode_rate | 0.0064 | [0.0000, 0.0139] | 0.975 |
| transition_and_impulse | reversed_actuator | detection_success | 0.0000 | [0.0000, 0.0000] | 0.000 |
| transition_and_impulse | reversed_actuator | detection_steps | 0.5156 | [-0.4688, 1.7188] | 0.838 |
