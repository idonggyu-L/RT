# AdEx-triggered continual transition adaptation

## 목표와 주장 범위

목표는 transition 종류를 분류해 사전에 준비한 expert를 고르는 것이 아니다. 하나의
frozen base policy와 하나의 online recovery path만 두고, 관측된 transition
`(s_t, a_t, s_{t+1})`로 recovery path를 test-time training(TTT)한다.

검증하려는 주장은 다음과 같다.

1. AdEx fast path는 작은 transition innovation이 연속될 때 이를 누적해 고정
   threshold보다 빨리 sparse TTT burst를 시작한다.
2. Bayesian slow path는 base와 recovery path의 장기 prediction-error reliability를
   이용해 일시적 impulse에는 base로 돌아가고 지속적인 transition shift에는 recovery
   control을 유지한다.
3. 두 시간 척도의 결합은 always-on TTT보다 update 수가 적고, threshold-only
   recovery보다 post-change regret과 failure exposure가 낮다.

이 주장은 새로운 dynamics를 즉시 완전히 학습한다거나 모든 RL 방법보다 우월하다는
주장이 아니다.

## 원문 Bayesian arbitration 확인

로컬 supplement `1-s2.0-S0896627313011252-mmc1.pdf`의 핵심은 다음과 같다.

- PE를 zero/negative/positive 세 범주로 양자화한다.
- `Dirichlet(1 + #PE0, 1 + #PE1, 1 + #PE2)` posterior를 사용한다.
- 각 범주의 `chi_i = E(theta_i) / Var(theta_i)`를 계산하고 zero-PE reliability를
  `chi = chi_0 / sum_i chi_i`로 정의한다.
- arbitration은 reliability를 즉시 weight로 쓰지 않고 두 상태 사이의 probability
  mass를 이동시킨다.

  `dp_MB/dt = alpha(chi_MF)(1-p_MB) - beta(chi_MB)p_MB`

- `alpha`는 MF에서 MB로, `beta`는 MB에서 MF로 이동하는 rate다.
- 최종 value는 `p_MB Q_MB + (1-p_MB) Q_MF`로 혼합한다.

`arbitration_ex.py`의 현재 `BayesRelEstimator`는 Dirichlet mean/variance 일부는
구현하지만, positive reward를 target category로 사용하고 실제 SPE/RPE를 만들지
않는다. 또한 `p_MB` probability-mass dynamics와 value/action mixing이 없으며 계산한
reliability를 CSV로만 저장한다. 따라서 원문 arbitration의 실행 가능한 구현으로
볼 수 없다.

Supplement에는 두 가지 내부 표기 불일치도 있다.

- prior 설명은 `sum lambda_i = 1`이라고 쓰지만 posterior 공식은 각 범주에 1을
  더해 `Dirichlet(1,1,1)`을 사용한다.
- 본문은 동률일 때 MB에서 habitual MF로 이동한다고 설명하지만, 인쇄된
  `alpha(1)=0.1`, `beta(1)=0.01`은 주어진 미분방정식상 MB 쪽으로 이동시킨다.

구현은 공식과 인쇄값을 재현하는 paper mode와, 설명대로 동률일 때 frozen base로
복귀하는 recovery-control mode를 분리한다. 두 설정은 반드시 ablation으로 함께
보고한다.

## 제안 구조

여기서는 paper의 MF/MB를 다음처럼 대응시킨다.

- MF/habitual: 학습이 끝난 frozen base policy와 frozen transition predictor
- MB/recovery: 하나의 online-adapted predictor와 그 predictor를 사용하는 recovery
  controller

매 step의 인과 순서는 다음과 같다.

1. 이전 step까지의 `p_MB`와 AdEx recovery state로 base/recovery action을 혼합한다.
2. 환경에서 `s_{t+1}`을 관측한다.
3. frozen predictor의 normalized SPE와 adapted predictor의 normalized SPE를 각각
   계산한다.
4. adapted predictor로도 아직 설명되지 않는 unresolved SPE와 predicted failure
   risk를 AdEx 및 다른 change detector에 동일하게 입력한다.
5. spike가 발생하면 최근 transition buffer로 TTT update를 여러 번 수행하고,
   recovery 기간에는 step당 한 번만 update한다.
6. 두 SPE history로 Bayesian reliability를 갱신하고 원문의 `p_MB` mass-flow 식을
   한 step 적분한다.
7. 갱신 결과는 다음 action부터 사용한다.

AdEx는 controller나 regime classifier가 아니다. 다음 세 meta-parameter만 조절한다.

- 현재 step에서 수행할 TTT gradient update 수
- TTT learning-rate multiplier
- 짧은 recovery window에서 보장할 최소 recovery-control weight

Bayesian arbitration은 더 느린 시간 척도에서 recovery weight를 유지하거나 base로
복귀시킨다.

## Failure-triggered TTT

실제 terminal failure를 기다리면 CartPole에서는 너무 늦다. 따라서 failure signal은
다음의 연속값으로 정의한다.

- normalized transition surprise
- safety margin: pole angle, cart boundary, task-specific termination margin
- short-horizon value/reward degradation

TTT objective는 reward label 없이 계산 가능한 one-step transition consistency를
기본으로 한다.

`L_TTT = ||(s_{t+1} - f_phi(s_t,a_t))/sigma||^2 + lambda||phi-phi_anchor||^2`

첫 CartPole 구현에서는 작은 dynamics adapter만 업데이트한다. 전체 policy를 매
step fine-tuning하지 않는다. recovery action은 adapted predictor를 이용한 짧은
horizon control 또는 policy residual로 만든다. 이렇게 해야 catastrophic forgetting과
online update 비용을 통제할 수 있다.

## CartPole transition protocol

DMC CartPole은 contact가 꺼져 있어 geom의 floor friction coefficient를 바꾸어도
physics가 변하지 않는다. 따라서 rail transition은 다음 MuJoCo joint parameter로
구현한다.

- `slider.frictionloss`: Coulomb friction force
- `slider.damping`: velocity-proportional viscous drag
- 선택적으로 `hinge_1.damping`: pole hinge friction

기본 transition family는 다음과 같다.

- mild/severe rail friction increase
- actuator gain loss와 polarity fault
- cart/pole mass 및 pole length shift
- hinge damping shift

각 family는 abrupt, gradual drift, temporary pulse를 분리한다. impulse-only control도
유지해 state disturbance를 transition shift로 오인하는지 확인한다.

## 비교군과 ablation

- Frozen policy
- Always-on TTT
- Fixed-threshold TTT
- CUSUM-TTT
- Page-Hinkley-TTT
- Bayesian arbitration only
- AdEx-TTT without Bayesian mass flow
- AdEx + Bayesian TTT
- Oracle parameter adaptation은 성능 상한선으로만 사용

모든 TTT 방법은 adapter 크기, replay window, 최대 gradient update budget을 맞춘다.
AdEx의 이점은 HMM보다 빠르다는 식이 아니라 threshold/CUSUM과 같은 change-trigger
baseline 대비 latency-regret-compute trade-off로 검증한다.

핵심 지표는 detection delay 외에 다음을 포함한다.

- post-change cumulative regret / reward AUC
- first-failure time과 failure rate
- recovery time과 stability after recovery
- false trigger rate on impulse-only episodes
- TTT gradient update 수와 wall-clock overhead
- backward transfer와 nominal-return degradation
- Bayesian `p_MB`, zero-PE reliability, AdEx spike trace

## DMC 작업 확장

1차 suite는 action/state 구조와 transition 종류가 겹치지 않도록 선택한다.

1. `cartpole/balance`: rail/hinge friction, mass, motor gain
2. `pendulum/swingup`: hinge damping/frictionloss, motor gain, pole mass
3. `reacher/easy`: 두 joint damping, actuator gain, link mass
4. `walker/walk`: ground contact friction, joint damping, actuator strength

CartPole과 Pendulum은 빠른 구조 검증용이고, Reacher와 Walker는 multi-action 및 contact
dynamics로 확장성을 확인한다. Walker까지 포함할 때는 linear CEM policy가 아니라
동일한 actor architecture와 작은 shared adapter를 모든 task에 사용해야 한다.

## 구현 상태

- `src/neuron_adaptation/continual_arbitration.py`: 원문 Dirichlet reliability,
  alpha/beta boundary, `p_MB` probability flow, AdEx TTT scheduler, causal action mixing
- `src/neuron_adaptation/dmc_transition.py`: DMC CartPole slider frictionloss/damping regime
- `tests/test_continual_arbitration.py`: posterior 공식, boundary rate, probability flow,
  causal action mixing 검증

다음 구현 단계는 CartPole에서 transition predictor adapter와 recovery controller를
연결해 위 ablation을 실행하는 것이다. 이 단계부터는 regime label과 regime별 expert를
사용하지 않는다.
