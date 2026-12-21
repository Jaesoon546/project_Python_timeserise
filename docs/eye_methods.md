# 눈병 진료건수 예측의 확장 분석

이전 단계 눈병 SARIMAX 노트북의 7-4~7-8(2026-12-21 폐기, 커밋 5e35722까지 기록 보존)과 [실행 모듈](../src/nhis_eye.py)에 적용했다. 최종 제출본은 [눈병담당](../notebooks/disease_review/눈병담당.ipynb)이며 여기서는 `design()`의 초기 감쇠 개입만 사용한다. 월별 진료건수로 의료 이용을 분석한다. 진료건수로 환자 수나 질병 발생률, 방역의 인과효과를 추정할 수는 없다.

## 선정 규칙

1. 2014년 1월부터 2022년 8월까지 104개월만 사용한다. 40개 후보 중 기존 절차로 차수를 고정한 다음 방역 더미만 있는 기본 모형과 초기 펄스·감쇠·램프를 각각 추가한 모형을 비교한다. 전체 차수와 개입의 모든 조합을 탐색한 결과는 아니다.
2. 각 원점의 방역 상태를 24개월 유지한다. 학습기간에 관측한 첫 0→1 전환월을 t=0으로 둔다. 전환 전 개입값은 0이다. 펄스는 첫 달만 1, 감쇠는 2^(-t/3), 램프는 min((t+1)/6, 1)이다. 반감기 3개월과 상한 6개월은 이번 탐색의 설계값이다. 방역 이전 두 원점에서는 개입 효과를 구분할 수 없다.
3. 세 원점의 예측이 모두 유효하고 80·104개월에 수렴, 조정 후 차분 입력 ADF·KPSS, AR·MA 근, 초기 13개월 제외 LB12·24와 JB가 모두 기준을 충족해야 한다. 검증 MASE 최소, 동률이면 세 원점 평균 최소 순이다. 전원 탈락 시 테스트를 보류한다. 다중 비교 보정은 하지 않았고 겹치는 검증창에서 작은 점수 차이는 개선의 확증이 아니다.
4. 원점별 MASE 분모는 해당 원점까지 전체 이력의 전년 동월 절대차 평균이다. 실제 진료일수 달력에 조건부로 예측한다. 재평가 기간은 이전 분석에서 이미 관측했다. 독립적인 검증에는 2024년 9월 이후 신규 자료가 필요하다.

## 보조 비교 읽기

- 구조적 시계열은 log1p 척도의 확률적 수준과 12개월 고정 또는 확률적 계절성을 추정한다. 잔차 검정 결과를 기록하며 SARIMAX의 근·차분 판정은 적용하지 않는다.
- 48·60·72개월 창은 1차 선정 차수를 유지한다. 세 원점이 모두 없는 창의 평균은 비워 둔다. 감쇠추세 HWES는 로그 척도의 가법 추세와 계절성을 사용한다.
- 결합은 원척도 점예측의 동일 가중 평균이다. 누락된 구성 모형을 빼고 가중치를 다시 계산하지 않는다. 원점별 예측 오차를 평가하며 구성 모형의 검정 통과를 결합 예측에 승계하지 않는다.
- 2022년 8월에 관측된 해제 후 자료는 4개월이다. 6개월에 걸친 해제 램프는 별도 예측 경로로만 저장한다. 2020년 8월에 해제 시점을 미리 사용할 수 없으므로 선정·채점에서는 제외한다.
- 09c_eye_methods.csv의 적격은 최종 선정 대상 여부다. 보조 모형의 False는 검정 탈락을 의미하지 않는다. 09d_eye_detail.csv에서 원점별 편향, 경고, 실패 사유와 진단을 확인한다. 편향은 예측에서 실제를 뺀 값으로 음수이면 과소예측이다.

## 논문과 적용 범위

| 연구 | 이 분석에서 사용한 근거 |
|---|---|
| [Box & Tiao (1975), Intervention Analysis with Applications to Economic and Environmental Problems](https://doi.org/10.1080/01621459.1975.10480264) | 외부 사건을 ARIMA 오차와 함께 모형화하는 개입분석의 근거다. |
| [Bernal, Cummins & Gasparrini (2017), Interrupted time series regression for the evaluation of public health interventions](https://pubmed.ncbi.nlm.nih.gov/27283160/) | 수준·기울기 변화, 일시적 충격처럼 서로 다른 개입 형태를 구분한다. 특정 반감기를 제시하는 근거로 쓰지 않았다. |
| [Harvey & Peters (1990), Estimation Procedures for Structural Time Series Models](https://doi.org/10.1002/for.3980090203) | 수준과 계절 성분을 상태공간 모형에서 분리하는 방법을 참고했다. |
| [Pesaran & Pick (2011), Forecast Combination Across Estimation Windows](https://doi.org/10.1198/jbes.2010.09018) | 구조 변화와 추정기간 선택의 영향을 검토하는 근거다. 이번 실험은 창별 민감도만 비교한다. |
| [Wang 외 (2023), Forecast combinations — An over 50-year review](https://www.sciencedirect.com/science/article/pii/S0169207022001480) | 단일 예측과 동일 가중 결합의 성능을 비교하는 근거다. |
| [Scientific Reports (2022), Changes in mean and variance of ophthalmic disease incidences during COVID-19 pandemic in Korea](https://doi.org/10.1038/s41598-022-24975-z) | 국내 NHIS 14개 안과 질환의 방역 전후 의료 이용 변화가 연구 동기다. 우리 눈병 집계의 정점이나 해제 후 회복 경로를 이 논문에서 가져오지 않았다. |
