# DMC CartPole transition-shift benchmark

이 실험은 공식 DeepMind Control Suite `cartpole/balance` XML, MuJoCo RK4 integration, dense balance reward를 사용합니다. regime 전환은 state를 연속적으로 인계하면서 MuJoCo model parameter만 바꿉니다.

정책 학습 seed는 7100 계열, policy validation은 8100 계열, 최종 64개 holdout은 9100부터이며 서로 겹치지 않습니다.

## 핵심 결과

- `transition_only/reversed_actuator`에서 Frozen RL 100%, Domain-randomized RL 100%, reversal을 학습에서 본 All-regime RL도 100% 실패했습니다. AdEx-HMM-RL은 0% 실패했습니다.
- `transition_and_impulse/long_heavy` 검출은 fixed-hazard HMM 17.1 step에서 AdEx-HMM 13.3 step으로 빨라졌습니다.
- 전이가 없는 impulse-only false-mode는 5.35%에서 7.04%로 증가했습니다. AdEx는 빠른 hazard opening과 오탐 사이의 trade-off입니다.
- 가장 강한 결론은 AdEx의 보편적 우위가 아니라, 상반된 transition kernel에서 causal mode inference가 memoryless stationary policy의 실패를 피한다는 것입니다.

## 결과

| Scenario | Model | Regime | Failure | DMC return/125 | Angle RMSE | Detection | False-mode |
|---|---|---|---:|---:|---:|---:|---:|
| transition_only | DMC Frozen RL | long_heavy | 0.000 | 124.9 | 0.23 | - | - |
| transition_only | DMC Frozen RL | short_light | 0.016 | 123.7 | 2.84 | - | - |
| transition_only | DMC Frozen RL | reversed_actuator | 1.000 | 43.7 | 215.28 | - | - |
| transition_only | DMC Domain-randomized RL | long_heavy | 0.000 | 125.0 | 0.09 | - | - |
| transition_only | DMC Domain-randomized RL | short_light | 0.000 | 124.7 | 0.07 | - | - |
| transition_only | DMC Domain-randomized RL | reversed_actuator | 1.000 | 37.6 | 243.75 | - | - |
| transition_only | DMC All-regime robust RL | long_heavy | 0.000 | 125.0 | 0.20 | - | - |
| transition_only | DMC All-regime robust RL | short_light | 0.000 | 124.9 | 0.41 | - | - |
| transition_only | DMC All-regime robust RL | reversed_actuator | 1.000 | 49.8 | 186.70 | - | - |
| transition_only | DMC Adaptive HMM-RL | long_heavy | 0.000 | 125.0 | 0.08 | 39.8 | 0.324 |
| transition_only | DMC Adaptive HMM-RL | short_light | 0.000 | 124.9 | 0.09 | 2.8 | 0.146 |
| transition_only | DMC Adaptive HMM-RL | reversed_actuator | 0.000 | 125.0 | 0.14 | 9.4 | 0.059 |
| transition_only | DMC AdEx-HMM-RL | long_heavy | 0.000 | 125.0 | 0.08 | 39.1 | 0.315 |
| transition_only | DMC AdEx-HMM-RL | short_light | 0.000 | 124.9 | 0.09 | 3.8 | 0.166 |
| transition_only | DMC AdEx-HMM-RL | reversed_actuator | 0.000 | 125.0 | 0.14 | 7.8 | 0.052 |
| transition_only | DMC Oracle RL | long_heavy | 0.000 | 125.0 | 0.05 | - | - |
| transition_only | DMC Oracle RL | short_light | 0.000 | 125.0 | 0.06 | - | - |
| transition_only | DMC Oracle RL | reversed_actuator | 0.000 | 125.0 | 0.08 | - | - |
| impulse_only | DMC Frozen RL | nominal | 0.000 | 125.0 | 0.08 | - | - |
| impulse_only | DMC Domain-randomized RL | nominal | 0.000 | 125.0 | 0.05 | - | - |
| impulse_only | DMC All-regime robust RL | nominal | 0.000 | 125.0 | 0.12 | - | - |
| impulse_only | DMC Adaptive HMM-RL | nominal | 0.000 | 125.0 | 0.14 | - | 0.053 |
| impulse_only | DMC AdEx-HMM-RL | nominal | 0.000 | 125.0 | 0.14 | - | 0.070 |
| impulse_only | DMC Oracle RL | nominal | 0.000 | 125.0 | 0.08 | - | - |
| transition_and_impulse | DMC Frozen RL | long_heavy | 0.000 | 124.6 | 0.57 | - | - |
| transition_and_impulse | DMC Frozen RL | short_light | 0.141 | 122.1 | 4.86 | - | - |
| transition_and_impulse | DMC Frozen RL | reversed_actuator | 1.000 | 38.2 | 242.38 | - | - |
| transition_and_impulse | DMC Domain-randomized RL | long_heavy | 0.000 | 125.0 | 0.16 | - | - |
| transition_and_impulse | DMC Domain-randomized RL | short_light | 0.000 | 124.2 | 0.10 | - | - |
| transition_and_impulse | DMC Domain-randomized RL | reversed_actuator | 1.000 | 35.4 | 254.82 | - | - |
| transition_and_impulse | DMC All-regime robust RL | long_heavy | 0.000 | 124.9 | 0.36 | - | - |
| transition_and_impulse | DMC All-regime robust RL | short_light | 0.000 | 124.9 | 0.57 | - | - |
| transition_and_impulse | DMC All-regime robust RL | reversed_actuator | 1.000 | 40.8 | 229.49 | - | - |
| transition_and_impulse | DMC Adaptive HMM-RL | long_heavy | 0.000 | 124.9 | 0.16 | 17.1 | 0.115 |
| transition_and_impulse | DMC Adaptive HMM-RL | short_light | 0.000 | 124.8 | 0.17 | 0.7 | 0.136 |
| transition_and_impulse | DMC Adaptive HMM-RL | reversed_actuator | 0.000 | 124.9 | 0.18 | 2.1 | 0.026 |
| transition_and_impulse | DMC AdEx-HMM-RL | long_heavy | 0.000 | 124.9 | 0.16 | 13.3 | 0.082 |
| transition_and_impulse | DMC AdEx-HMM-RL | short_light | 0.000 | 124.8 | 0.18 | 0.7 | 0.160 |
| transition_and_impulse | DMC AdEx-HMM-RL | reversed_actuator | 0.000 | 125.0 | 0.16 | 1.3 | 0.019 |
| transition_and_impulse | DMC Oracle RL | long_heavy | 0.000 | 125.0 | 0.07 | - | - |
| transition_and_impulse | DMC Oracle RL | short_light | 0.000 | 125.0 | 0.10 | - | - |
| transition_and_impulse | DMC Oracle RL | reversed_actuator | 0.000 | 125.0 | 0.11 | - | - |

## 해석 범위

- Frozen/Domain-randomized/All-regime RL은 DMC rollout return으로 CEM 학습한 고정 linear policy입니다.
- Domain randomization은 positive motor gear만 보고 polarity reversal은 holdout fault입니다.
- All-regime policy는 reversal까지 학습하지만 하나의 memoryless mapping을 사용합니다.
- Adaptive 방법은 후보 MuJoCo model과 regime별 expert를 사전에 압니다. zero-shot model learning 주장이 아닙니다.
- 모든 filter update는 transition을 관측한 뒤 수행되어 다음 action부터만 사용됩니다.
- AdEx gate는 별도 seed 8500--8507에서 long/heavy latency, impulse-only false-mode, event 수를 함께 평가해 선택했습니다.
- 따라서 결과는 정식 DMC physics 위의 structured online mode inference 검증이며 PPO/SAC/RNN 전체를 대표하지 않습니다.

## AdEx vs fixed-hazard HMM paired bootstrap

양수는 AdEx-HMM 개선 방향입니다.

| Scenario | Regime | Metric | N | Improvement | 95% CI | P(positive) |
|---|---|---|---:|---:|---:|---:|
| transition_only | long_heavy | dmc_return | 64 | -0.0025 | [-0.0080, 0.0008] | 0.159 |
| transition_only | long_heavy | angle_RMSE_deg | 64 | -0.0056 | [-0.0175, 0.0024] | 0.141 |
| transition_only | long_heavy | false_mode_rate | 64 | 0.0097 | [-0.0204, 0.0410] | 0.728 |
| transition_only | long_heavy | detection_steps | 58 | 1.8793 | [-2.6897, 6.6207] | 0.785 |
| transition_only | short_light | dmc_return | 64 | 0.0061 | [-0.0002, 0.0131] | 0.971 |
| transition_only | short_light | angle_RMSE_deg | 64 | 0.0012 | [-0.0024, 0.0046] | 0.778 |
| transition_only | short_light | false_mode_rate | 64 | -0.0194 | [-0.0278, -0.0115] | 0.000 |
| transition_only | short_light | detection_steps | 64 | -1.0312 | [-1.7348, -0.3750] | 0.001 |
| transition_only | reversed_actuator | dmc_return | 64 | -0.0012 | [-0.0053, 0.0029] | 0.279 |
| transition_only | reversed_actuator | angle_RMSE_deg | 64 | 0.0012 | [-0.0117, 0.0153] | 0.556 |
| transition_only | reversed_actuator | false_mode_rate | 64 | 0.0077 | [-0.0016, 0.0187] | 0.945 |
| transition_only | reversed_actuator | detection_steps | 64 | 1.5625 | [-0.3906, 3.7035] | 0.939 |
| impulse_only | nominal | dmc_return | 64 | -0.0008 | [-0.0019, 0.0003] | 0.074 |
| impulse_only | nominal | angle_RMSE_deg | 64 | 0.0019 | [-0.0015, 0.0056] | 0.855 |
| impulse_only | nominal | false_mode_rate | 64 | -0.0169 | [-0.0237, -0.0101] | 0.000 |
| transition_and_impulse | long_heavy | dmc_return | 64 | -0.0024 | [-0.0194, 0.0148] | 0.394 |
| transition_and_impulse | long_heavy | angle_RMSE_deg | 64 | 0.0086 | [-0.0109, 0.0297] | 0.803 |
| transition_and_impulse | long_heavy | false_mode_rate | 64 | 0.0323 | [0.0127, 0.0542] | 1.000 |
| transition_and_impulse | long_heavy | detection_steps | 64 | 3.7969 | [1.0309, 7.1879] | 0.998 |
| transition_and_impulse | short_light | dmc_return | 64 | 0.0028 | [-0.0092, 0.0141] | 0.680 |
| transition_and_impulse | short_light | angle_RMSE_deg | 64 | -0.0062 | [-0.0134, 0.0000] | 0.026 |
| transition_and_impulse | short_light | false_mode_rate | 64 | -0.0244 | [-0.0331, -0.0154] | 0.000 |
| transition_and_impulse | short_light | detection_steps | 64 | -0.0312 | [-0.2500, 0.1719] | 0.364 |
| transition_and_impulse | reversed_actuator | dmc_return | 64 | 0.0045 | [-0.0014, 0.0106] | 0.937 |
| transition_and_impulse | reversed_actuator | angle_RMSE_deg | 64 | 0.0133 | [0.0018, 0.0248] | 0.985 |
| transition_and_impulse | reversed_actuator | false_mode_rate | 64 | 0.0079 | [0.0035, 0.0126] | 1.000 |
| transition_and_impulse | reversed_actuator | detection_steps | 64 | 0.8125 | [0.3438, 1.3125] | 1.000 |
