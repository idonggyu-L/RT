# Neuronal Spike-Frequency Adaptation

Allen Cell Types Database의 실제 Long Square 기록으로 EIF, AdEx, 3-state
Poisson HMM을 비교하는 재현 가능한 텀프로젝트입니다. HW3 PDF의 EIF/AdEx
설정과 발화 적응 분석을 바탕으로 구현했습니다.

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

결과는 `results/`에 저장됩니다. 이 1-neuron 검증 데이터에는 동일 전류의 반복
sweep이 없으므로, 입력 전류를 conditioning하지 않는 HMM은 여러 전류 세기의
발화열을 함께 학습합니다. 최종 보고서에서는 이를 제한점으로 밝히고, 후속
실험에서는 같은 세포 유형의 여러 뉴런에서 좁은 전류 범위를 모으는 것이
적절합니다.

### HW3 패키지 충돌 참고

`neurodynex3==1.0.4`는 메타데이터에서 SciPy 1.12.0과 Matplotlib 3.8.3을
고정하지만 AllenSDK 2.16.2는 SciPy `<1.11`을 요구합니다. 따라서 이 환경은
AllenSDK 조건을 우선하며, `neurodynex3`는 의존성 고정 없이 별도로 설치했습니다.
프로젝트 파이프라인의 EIF/AdEx 구현은 Brian2/Neurodynex 실행에 의존하지
않습니다.

HW3 호환성 확인은 다음 명령으로 재현할 수 있습니다.

```bash
python scripts/verify_hw3.py
```

PDF와 동일하게 spike 9개와 ISI
`[2.67, 3.59, 5.67, 14.49, 36.42, 36.62, 36.61, 36.61] ms`가 출력됩니다.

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
