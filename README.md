# Neuronal Spike-Frequency Adaptation


## 환경

`csn`은 Python 3.10 환경입니다. 현재 설치된 핵심 버전은 다음과 같습니다.

- AllenSDK 2.16.2
- hmmlearn 0.3.3
- Brian2 2.5.4
- NumPy 1.23.5 / SciPy 1.10.1 / pandas 1.5.3

환경 활성화 및 실행:

```bash
conda activate csn
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
python run_project.py
```

`run_project.py`는 공식 예제 뉴런 `464212183`을 필요할 때 자동으로 내려받고,
다음 과정을 수행합니다.

1. Long Square sweep 추출과 50 ms spike-count binning
2. 발화가 있는 양의 전류 sweep의 80/20 train/test 분할
3. EIF 및 AdEx 파라미터 fitting
4. 3-state Poisson HMM의 unsupervised Baum–Welch 학습
5. Viterbi 상태 및 Forward–Backward posterior 추론
6. Spike-count MAE, firing-rate RMSE, adaptation-ratio error 비교
7. 원자료, 테스트 예측, HMM 상태, AdEx/HMM 적응 dynamics 저장


## 고도화: 다중 뉴런 분석

`run_advanced.py`는 같은 `Sst-IRES-Cre / VISp layer 5 / aspiny` 유형의
뉴런 20개를 사용합니다. 절대 전류 대신 각 뉴런의 Long Square rheobase보다
약 `+100 pA`인 sweep을 선택해 자극 조건을 통제합니다.

추가된 분석:

- neuron 단위 train/test 분리(15/5)와 adaptation 분위수 기반 층화
- EIF/AdEx의 population-level robust pseudo-Huber fitting
- 2–5 state Poisson HMM의 4회 다중 초기화
- AIC/BIC를 이용한 hidden-state 수 선택
- 테스트 neuron bootstrap 2,000회 신뢰구간
- EIF 대비 paired bootstrap 개선 확률
- HMM rate-drop과 Allen adaptation feature의 Spearman 상관분석

실행:

```bash
conda activate csn
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
python scripts/select_cohort.py  # cohort를 다시 선별할 때만
python run_advanced.py
```

NWB 캐시는 `data/cell_types/`에 약 1.2 GB가 저장되며, 재실행 시 다시
다운로드하지 않습니다. 고도화 결과와 해석은 `results_advanced/SUMMARY.md`에
정리되어 있습니다.

## 확장: 순간 적응이 필요한 CartPole

`run_cartpole.py`는 외부 Gym 의존성 없이 non-stationary continuous-action
CartPole을 실행합니다. 한 episode 안에서 pole/cart 파라미터와 actuator가
갑자기 바뀌며, Gaussian-emission HMM이 매 transition의 dynamics residual로
현재 regime posterior를 온라인 갱신합니다. 이 posterior로 regime별 LQR
controller를 혼합해 **다음 step부터** 행동을 적응시킵니다.

추가로 `AdEx-gated HMM`은 고정-hazard HMM 업데이트 뒤에도 기존 regime으로
설명되는 `unresolved surprise`를 빠른 AdEx 상태 `v`에 누적합니다. threshold
event가 발생하면 HMM self-transition을 4 step 동안만 낮추고, 느린 상태 `w`를
크게 올려 같은 교란에 대한 반복 event를 억제합니다. 강한 Bayesian evidence로
HMM이 이미 regime을 바꾼 경우에는 gate가 개입하지 않습니다.

비교 대상은 고정 nominal controller, regime expert의 uniform mixture,
고정-hazard adaptive HMM, AdEx-gated HMM, 실제 regime label을 받는 oracle입니다.
모든 controller에는 동일한 초기조건·외력 noise·switch impulse가 적용됩니다.

```bash
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
python run_cartpole.py
python render_cartpole_video.py  # 대표 holdout episode 애니메이션
```

결과는 `results_cartpole/`에 저장됩니다.

- `aggregate_metrics.csv`: switch별 failure rate, angle RMSE, recovery/detection latency
- `episode_switch_metrics.csv`: episode 단위 원자료
- `adex_vs_hmm_paired.csv`: 두 adaptive filter의 paired bootstrap 비교
- `filter_diagnostics_summary.csv`: regime accuracy와 stationary 오분류/event 진단
- `sample_trajectories.csv`: 공통-noise 예시 trajectory
- `experiment.json`: dynamics, HMM 및 controller 설정
- `figures/`: 실시간 posterior와 switch-aligned 성능 비교
- `cartpole_adex_result.gif`: CartPole, posterior, AdEx event를 합친 결과 영상
- `SUMMARY.md`: 핵심 수치와 해석

여기서 외력 impulse만으로는 robustness를, 이후 지속되는 dynamics 변경에 대한
posterior 전환과 recovery time은 adaptation을 측정합니다. 필터는 현재
transition을 본 뒤에만 갱신되므로 switch label이나 미래 정보를 사용하지 않습니다.
후보 dynamics와 regime별 LQR expert는 미리 주어지므로, 이 실험의 범위는 알려진
후보 중 online regime identification과 controller switching입니다. 보지 못한
dynamics로의 zero-shot 적응을 주장하는 실험은 아닙니다.

AdEx gate 파라미터는 별도 seed 구간에서 선택하고, 기본 실행은 겹치지 않는 64개
holdout seed를 사용합니다. Holdout에서 gate는 `long_heavy`의 paired detection
latency를 평균 4.10 step 줄였고 overall regime accuracy를 약 0.89%p 높였습니다.
다만 dynamics scenario 자체는 같으므로 새로운 유형의 변화에 대한 외부 검증은
추가로 필요합니다.

## 확장: transition shift에 대한 RL 비교

`run_transition_rl.py`는 controller까지 rollout return만으로 학습한 CEM 기반
연속제어 RL로 바꾸고, 다음 세 조건을 64개 holdout episode에서 분리해 평가합니다.

- `transition_only`: impulse 없이 transition kernel만 변경
- `impulse_only`: transition은 nominal로 유지하고 외력 impulse만 적용
- `transition_and_impulse`: 둘을 동시에 적용

Frozen nominal RL, 양의 actuator 범위에서 학습한 domain-randomized RL,
polarity reversal까지 학습에서 본 single-policy robust RL을 regime별 RL expert를
사용하는 HMM-RL/AdEx-HMM-RL 및 oracle과 비교합니다. All-regime 정책도 하나의
memoryless mapping이라 같은 observation에서 서로 반대인 actuator action을 동시에
낼 수 없다는 점을 직접 시험합니다.

```bash
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
python run_transition_rl.py
python render_transition_rl_video.py
```

결과는 `results_transition_rl/`에 저장됩니다. 학습 seed(4100 계열), AdEx validation
seed(5100--5107), 최종 평가 seed(6200--6263)는 겹치지 않습니다. `SUMMARY.md`에
전체 표와 paired bootstrap, `transition_rl_result.gif`에 transition-only 대표
episode가 저장됩니다. 이 실험의 정확한 주장은 모든 RL이 실패한다는 것이 아니라,
숨은 transition mode가 상반된 action mapping을 요구할 때 고정 stationary policy는
즉시 대응할 수 없고 causal mode inference가 짧은 적응을 가능하게 한다는 것입니다.

## 정식 DMC CartPole benchmark

`run_dmc_transition.py`는 위 실험을 공식 DeepMind Control Suite
`cartpole/balance`로 옮긴 버전입니다. DMC CartPole XML, MuJoCo RK4 integration,
dense balance reward를 그대로 사용하며, regime 전환 시 현재 state를 유지한 채
cart/pole mass, pole length, motor gear가 다른 MuJoCo model로 교체합니다. 공식
CartPole XML은 contact가 꺼져 있으므로 마찰 변화는 바닥 geom friction이 아니라
cart slider의 Coulomb friction loss와 viscous damping 변화로 구현합니다. 기본
순서는 `nominal → long/heavy → short/light → high rail friction → reversed actuator`
이고 2초마다 state를 유지한 채 transition kernel만 교체합니다.

```bash
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache/xdg"
export MUJOCO_GL=disable
python run_dmc_transition.py

# macOS에서 실제 MuJoCo frame 영상 생성
MUJOCO_GL=glfw mjpython render_dmc_transition_video.py
```

결과는 `results_dmc_transition/`에 별도로 저장됩니다. `dmc_transition_result.gif`는
도식이 아니라 MuJoCo가 렌더링한 실제 DMC frame을 사용합니다. 정책 학습
(7100 계열), policy validation(8100 계열), AdEx gate validation(8500--8507),
최종 holdout(9100--9163)은 분리되어 있습니다.

## Continual transition adaptation 설계

regime별 expert 선택을 제거하고 `AdEx fast alarm → failure-triggered TTT → Bayesian
long-term arbitration`으로 확장하는 설계와 원문 수식 대조는
[`CONTINUAL_ADAPTATION_DESIGN.md`](CONTINUAL_ADAPTATION_DESIGN.md)에 정리했습니다.
원문의 Dirichlet reliability와 두 상태 probability-mass flow는
`src/neuron_adaptation/continual_arbitration.py`에 독립 모듈로 구현되어 있습니다.

CartPole rail friction에 대해 regime expert 없이 frozen policy와 하나의 online
residual dynamics adapter를 사용하는 첫 구조 검증은 다음처럼 실행합니다.
비교군은 Frozen, Always-TTT, fixed-threshold TTT, CUSUM-TTT,
Page-Hinkley-TTT 및 Bayesian-only TTT를 포함하며 모든 event detector는 같은
TTT burst/recovery budget을 사용합니다.

```bash
export MUJOCO_GL=disable
python run_dmc_continual_friction.py
```

결과는 `results_dmc_continual_friction/`에 저장됩니다.

네 task holdout 비교(`cartpole/balance`, `point_mass/easy`,
`reacher/easy`, `reacher/hard`)는 다음처럼 실행합니다. 모든 task에 동일하게
`mass+damping → actuator gain loss → actuator reversal+2-step delay`를 숨겨서
적용하고, task별 performance·recognition latency·recovery step·TTT update 수를
각각 표로 저장합니다.

```bash
export MUJOCO_GL=disable
python run_dmc_four_task.py
python render_dmc_four_task_video.py
```

결과 표는 `results_dmc_four_task/SUMMARY.md`, 애니메이션은
`results_dmc_four_task/four_task_result.gif`에 저장됩니다.
