# 다중 뉴런 고도화 분석 결과

## 설계

- 세포 유형: `Sst-IRES-Cre / VISp layer 5 / aspiny`
- 뉴런 수: 20개
- 자극 조건: 각 뉴런의 rheobase보다 `+90~110 pA`인 Long Square sweep
- 관측: 1초 자극을 50 ms 단위로 나눈 spike count
- 분할: neuron 단위 train 15개 / test 5개
- 테스트 뉴런은 Allen adaptation feature의 낮음·중간·높음 구간에서 층화 선택
- EIF/AdEx: 집단 수준 pseudo-Huber fitting
- HMM: 2–5 states, 각 4회 초기화 후 BIC 선택
- 불확실성: 테스트 뉴런 bootstrap 2,000회

## HMM 상태 수 선택

| States | Log-likelihood | AIC | BIC |
|---:|---:|---:|---:|
| 2 | -377.87 | 765.75 | 784.27 |
| **3** | **-349.04** | **720.07** | **760.81** |
| 4 | -339.40 | 716.80 | 787.17 |
| 5 | -338.69 | 735.38 | 842.79 |

BIC 기준으로 3-state 모델이 선택됐습니다. 상태별 Poisson rate는 약
`0.01`, `1.64`, `3.53 spikes/50 ms`입니다. 고발화 상태는 한 bin 뒤에도
유지될 확률이 약 0.845이지만, 저발화 상태로 이동할 확률이 약 0.070입니다.
저발화 상태는 사실상 absorbing state로 학습됐습니다. 집단 posterior에서는
자극 시작 직후 고발화 상태가 우세하고 약 300–350 ms 이내 저발화 상태가
우세해져 spike-frequency adaptation과 일치합니다.

## 테스트 성능과 bootstrap 95% 구간

| Model | Spike-count MAE | Firing-rate RMSE (Hz) | Adaptation-ratio error |
|---|---:|---:|---:|
| EIF | 0.980 [0.610, 1.360] | 24.28 [17.40, 31.16] | 0.582 [0.363, 0.812] |
| AdEx | 0.730 [0.450, 1.000] | 18.05 [13.21, 22.90] | 0.244 [0.133, 0.367] |
| **Poisson HMM** | **0.532 [0.409, 0.685]** | **14.78 [11.81, 16.99]** | **0.082 [0.057, 0.107]** |

paired bootstrap에서 AdEx는 EIF보다 spike MAE 0.250, firing-rate RMSE
6.23 Hz, adaptation-ratio error 0.338 개선됐습니다. HMM의 EIF 대비 개선량은
각각 0.448, 9.50 Hz, 0.501입니다. 개선 확률은 HMM spike MAE 0.980,
firing-rate RMSE 0.997, adaptation-ratio error 1.000이었습니다.

HMM 예측은 현재 bin의 관측값을 사용하지 않고 이전 bin까지의 관측으로 다음
bin을 예측하는 one-step filtering 방식입니다. Viterbi와 상태 posterior는 전체
sequence를 이용한 사후 해석입니다.

## Allen adaptation feature와의 관계

- 실제 early-to-late rate drop: Spearman rho = 0.683, p = 0.0009
- HMM 추론 rate drop: Spearman rho = 0.553, p = 0.0114

실제 발화열과 HMM 추론 모두 Allen adaptation feature와 유의한 양의 상관을
보였습니다. 다만 cohort를 adaptation 상위 세포 중심으로 선택했으므로 이
결과를 전체 Sst 뉴런에 일반화할 수 없습니다.

## 해석 시 주의점

- 테스트 뉴런이 5개뿐이어서 bootstrap 구간은 모집단 불확실성을 충분히
  반영하지 못합니다.
- 같은 세포 유형 안에서도 발화수가 5–104개로 이질적입니다. 특히 한 학습
  뉴런의 104 spikes 때문에 robust loss를 사용했습니다.
- HMM은 테스트 sequence의 과거 관측으로 해당 뉴런의 상태를 온라인 보정하지만,
  EIF/AdEx는 집단 공통 파라미터만 사용합니다. 따라서 순수한 모델 구조 비교와
  online personalization 효과가 함께 포함됩니다.
- 다음 단계는 독립 cohort, nested cross-validation, input-output HMM 또는
  neuron random effect를 포함한 hierarchical model입니다.

## 산출물

- `cohort_split.csv`: 뉴런 메타데이터와 train/test 분할
- `advanced_test_predictions.csv`: 테스트 뉴런별 bin 예측
- `hmm_model_selection.csv`: AIC/BIC 상태 수 비교
- `bootstrap_metrics.csv`: 성능 및 bootstrap 구간
- `comparisons_vs_eif.csv`: EIF 대비 paired 개선량
- `adaptation_relationship.csv`: Allen feature와 추론 adaptation
- `advanced_model_parameters.json`: 최종 모델 파라미터
- `figures/`: cohort heatmap, BIC, 예측, 상태 dynamics, 상관 그림
