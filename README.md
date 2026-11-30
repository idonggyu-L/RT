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
