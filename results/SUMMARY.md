# 실행 결과 요약

## 데이터와 분할

- Allen Cell Types Database 예제 뉴런: `464212183`
- Long Square sweep: 21개
- 양의 전류이며 발화가 있는 모델링 대상: 10개
- 학습: 8개 sweep (70, 80, 90, 110, 130, 190, 210, 230 pA)
- 테스트: 2개 sweep (150, 170 pA)
- 자극 구간: 1초, 관측 bin: 50 ms

## 테스트 결과

| Model | Spike-count MAE | Firing-rate RMSE (Hz) | Adaptation-ratio error |
|---|---:|---:|---:|
| EIF | 0.2750 | 11.4018 | 0.3250 |
| AdEx | 0.2750 | 10.4881 | 0.3375 |
| Poisson HMM | 0.6134 | 14.6380 | 0.2886 |

AdEx는 EIF와 같은 spike-count MAE를 보이면서 firing-rate RMSE를 낮췄습니다.
HMM은 adaptation-ratio error는 가장 낮았지만, 전체 spike-count 및 firing-rate
예측 오차는 더 컸습니다.

## HMM 해석

3개 상태의 Poisson rate는 각각 약 0.20, 1.14, 2.73 spikes/50 ms입니다.
학습된 transition matrix의 대각 원소가 거의 1이므로, 현재 데이터에서는 상태가
시간에 따른 adaptation 단계보다 서로 다른 입력 전류의 평균 firing-rate 수준을
주로 나타냅니다. 이는 한 뉴런에서 동일 전류 반복 sweep이 없고, HMM이 입력
전류를 직접 conditioning하지 않는 데서 생긴 결과입니다.

최종 실험에서는 동일하거나 유사한 세포 유형의 여러 뉴런을 모아 좁은 전류
범위별로 별도 HMM을 학습하거나, 입력 전류를 포함하는 input-output HMM으로
확장하는 것이 필요합니다.

## 산출물

- `all_long_square_sweeps.csv`: 전체 Long Square 전처리 요약
- `model_sweeps.csv`: train/test 분할
- `model_parameters.json`: EIF, AdEx, HMM 학습 파라미터
- `metrics.csv`: 세 모델의 평가 지표
- `test_predictions.csv`: 테스트 bin별 관측값과 예측값
- `figures/01_raw_long_square.png`: 실제 전류/전압 기록
- `figures/02_test_predictions.png`: 모델별 테스트 예측
- `figures/03_hmm_states.png`: Viterbi 및 Forward–Backward 결과
- `figures/04_adaptation_dynamics.png`: AdEx adaptation current와 HMM posterior

## 체크리스트

- [x] Allen Cell Types Database 다운로드
- [x] Long Square stimulus 추출
- [x] Spike-count sequence 생성
- [x] EIF parameter fitting
- [x] AdEx parameter fitting
- [x] Unsupervised Poisson HMM 학습
- [x] Viterbi / Forward–Backward 분석
- [x] 세 모델의 test prediction 성능 비교
- [x] Adaptation dynamics 시각화
