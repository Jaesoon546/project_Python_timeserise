# 5차 팀프로젝트 · 전국 4대 질환 일별 진료건수 시계열 분석

국민건강보험공단(NHIS) 전국 일별 진료건수(2014-01-01 ~ 2024-08-31, 3,896일)로
**감기 · 눈병 · 천식 · 피부염** 의 계절성, 공휴일 효과, 구조 변화를 분석하고 질환별 예측 성능을 비교한다.
네 명의 질환 담당자가 **같은 템플릿, 같은 분할, 같은 지표**로 작업하고 팀장이 결과를 합친다.

## 폴더 구성

```
├── notebooks/00_template.ipynb   # 공통 분석 템플릿 (DISEASE 한 줄만 바꿔서 사용)
├── notebooks/10_var_varmax_es.ipynb  # 4개 질환 동시 분석: VAR·VARMA·VARMAX·SES·HWES (팀장)
├── src/nhis_ts.py                # 공통 상수·함수 (분할, 외생변수, 지표, 롤링 예측, 검정)
├── src/nhis_mv.py                # 다변량·지수평활 함수 (VAR 롤링, VARMAX, 주별 집계, SES/HWES 롤링)
├── tests/test_nhis_ts.py         # 공통 모듈 단위 테스트 (합성 데이터, pytest)
├── tests/test_nhis_mv.py         # 다변량 모듈 단위 테스트 (차분 역변환, 누수 없음, 주별 분할)
├── results/<slug>/               # 실행 시 자동 생성되는 표·그림 (저장소에는 올리지 않음)
└── requirements.txt
```

| 질환 | DISEASE | 대상 열 | EDA 전용 구간 열 | 결과 폴더 |
|---|---|---|---|---|
| 감기 | `"감기"` | `감기진료건수` | `cold_phase_eda` | `results/cold` |
| 눈병 | `"눈병"` | `눈병진료건수` | `eye_phase_eda` | `results/eye` |
| 천식 | `"천식"` | `천식진료건수` | `asthma_phase_eda` | `results/asthma` |
| 피부염 | `"피부염"` | `피부염진료건수` | `dermatitis_phase_eda` | `results/dermatitis` |

## 시작하기 (공용 GCP 서버 Jupyter)

```bash
cd ~
git clone https://github.com/Jaesoon546/project_Python_timeserise.git
cd project_Python_timeserise
cp notebooks/00_template.ipynb notebooks/cold_analysis.ipynb   # 본인 질환 slug 로
```

1. `notebooks/<slug>_analysis.ipynb` 를 열고 **0. 설정** 셀의 `DISEASE` 를 본인 질환으로 바꾼다.
2. 위에서부터 실행한다. 데이터는 `%run /usr/local/share/p3/nhis.py` → `load_nhis()` 로 자동으로 읽는다.
3. ✍️ 표시 칸에 해석을 직접 쓴다. 차분(6장 `D_SEASONAL`, `D_REGULAR`)과 후보 목록(7장 `CANDIDATES`)은 본인 분석 결과에 맞게 고친다.
4. 서버 밖(로컬, Colab)에서는 `LOCAL_CSV = "NHIS_national_ready.csv"` 처럼 경로를 지정한다. CSV 는 저장소에 올리지 않는다.

라이브러리가 없으면 `pip install --user -r requirements.txt`. 그래프 한글이 깨지면 팀장에게 `fonts-nanum` 설치를 요청한다.

## 템플릿 구성

| 장 | 내용 | 주요 함수 |
|---|---|---|
| 1 | 로딩·검증 (3896×24, 날짜 연속, 결측·음수) + 예외 테스트 | `nt.prepare`, `nt.validate` |
| 2 | EDA: 추이, 연도별(1~8월 맞춤), 월·요일·계절, 공휴일 효과, 구조변화 구간 | `nt.make_exog` |
| 3 | 분해: MSTL(7, 365), 계절성·추세 강도 | `statsmodels MSTL` |
| 4 | 학습·검증·테스트 분할 (팀 공통) | `nt.split` |
| 5 | 정상성: 원본·d=1·D=1(7)·복합 차분의 ADF·KPSS | `nt.stationarity_table` |
| 6 | ACF·PACF (계절 시차 7·14·21·28 표시) | `plot_acf`, `plot_pacf` |
| 7 | 기준(전주 같은 요일) vs ARIMA·SARIMA·SARIMAX 후보, 검증 구간 비교 | `nt.compare_candidates` |
| 8 | 최종 모형 학습+검증 재적합, 테스트 7일 롤링 예측, 95% 구간 | `nt.rolling_forecast`, `nt.metrics` |
| 9 | 잔차 진단: Ljung–Box(7·14·28), Jarque–Bera, 진단 그림 | `nt.residual_tests` |
| 10 | 팀 취합용 `summary.csv` 저장 | `nt.save_table` |
| 11 | 보고서 작성 칸 (4차 형식: 알고리즘·복잡도, 사용 함수, 예외처리·검증, 결과 해석, 한계·개선) | |

## 팀 공통 기준 (추천안, 팀 합의 후 확정)

`src/nhis_ts.py` 상단 상수로 고정되어 있다. 바꿀 때는 팀 합의 후 이 파일만 고쳐서 네 명이 같이 쓴다.

| 항목 | 추천 | 이유 |
|---|---|---|
| 학습 | 2014-01-01 ~ 2022-08-31 | 코로나 이전·중·이후 일부 포함 |
| 검증 | 2022-09-01 ~ 2023-08-31 (365일) | 모형·차수·외생변수 선택에만 사용 |
| 테스트 | 2023-09-01 ~ 2024-08-31 (366일) | 마지막 1년, 네 질환의 정점 계절(겨울·여름)이 모두 포함. **한 번만 평가** |
| 예측 방식 | 7일 앞 롤링 (파라미터 고정, 7일마다 실제값 갱신) | 일별 자료에서 1년을 한 번에 예측하면 평균으로 수렴해 비교 의미가 약함. 주 단위 운영 예측을 가정 |
| 비교 기준 | 전주 같은 요일 값 (seasonal naive, lag 7) | 기획안의 기준 예측과 동일, 롤링 7일과 같은 정보량 |
| 지표 | MAE, RMSE, WAPE(%), **MASE** | 질환 간 규모 차이가 커서 MASE 로 비교. MAPE 는 공휴일 소수값에서 폭주해 WAPE 로 대체 |
| 모델 척도 | log1p (평가는 원 척도) | 공휴일 감소가 평소의 9~28% 수준인 '비율' 효과라 로그에서 덧셈으로 표현됨 |
| 외생변수 | 평일 공휴일, 주말 공휴일, 공휴일 직전·직후, 연간 푸리에 sin/cos 3쌍, 방역기간 더미 | 모두 예측 시점에 미리 알 수 있는 값 |
| 방역기간 더미 | 2020-02-23 ~ 2022-04-17 (정책 일자) | 데이터로 추정한 `*_phase_eda` 대신 사전에 정해진 날짜 사용 |

**금지:** `*_phase_eda` 4개 열은 테스트 기간을 포함한 전체 관측값으로 만든 변수라 **EDA 에서만** 쓴다.
`make_exog` 는 이 열들을 넣지 않으며, 넣으면 assert 로 멈춘다.

## 다변량·지수평활 노트북 (`10_var_varmax_es.ipynb`)

네 질환을 한꺼번에 다루는 VAR 계열과 지수평활(SES, HWES)을 질환별 SARIMAX 와 **같은 분할·같은 지표·같은 7일 롤링**으로 평가한다.
결과는 `results/multivariate/` 에 저장되고 `summary.csv` 는 질환별 템플릿과 같은 열 이름이라 팀장 취합 코드에 그대로 들어간다.

| 장 | 내용 |
|---|---|
| 1 | 로딩·검증, 예외 테스트 (결측, 행 누락, 잘못된 차분, 불연속 평가 구간, phase_eda 누수) |
| 2 | 다변량 EDA: 수준 비교, 수준/차분 상관, 교차상관, 공휴일·요일 효과, 구조변화(EDA 전용), 주별 집계 |
| 3 | 분할 (일별 = 템플릿과 동일, 주별 = 7일이 모두 한 구간에 있는 주만) |
| 4 | 정상성 ADF·KPSS (일별·주별, 질환별) |
| 5 | VAR 차수 선택(AIC·BIC·HQ·FPE), 그랜저 인과(차분 VAR / 달력 통제 VARX), 요한센 공적분 |
| 6 | 일별 VAR·VARX 후보 비교, 안정성, 충격반응(IRF)·분산분해(FEVD) |
| 7 | 일별 SES·HWES (질환별, 평활계수 표) |
| 8 | 주별 VARMA·VARMAX (표준화, MLE 수렴 확인), 일별 모형의 주 합계 비교 |
| 9 | 검증 비교, 계열별 1개 선택 |
| 10 | 테스트 1회 평가 (일별·주별), 95% 구간 포함률, 예측 그림, 오차 큰 날 |
| 11 | 잔차 진단 (다변량 포트맨토, Ljung–Box, 정규성) |
| 12–13 | 팀 취합 summary, 보고서 칸 (알고리즘·복잡도, 사용 함수, 검증, 해석, 한계) |

실행 시간은 4코어 기준 약 12분이며 대부분이 주별 VARMA·VARMAX 최우추정이다. 빠르게 확인할 때는 0장에서 `RUN_VARMA = False`.
일별 4변량 VARMA 는 상태 차원이 커서 현실적으로 적합하기 어려워 주 합계로 적합한다 (노트북 첫 칸 설명 참고).

## 결과 취합 (팀장)

각자 `results/<slug>/summary.csv` 가 생기면 아래로 한 표를 만든다.

```python
import glob, pandas as pd
summary = pd.concat(pd.read_csv(p, encoding="utf-8-sig") for p in glob.glob("results/*/summary.csv"))
summary.sort_values("테스트 MASE")
```

결과 파일 이름은 모두 같다: `01_trend.png` … `14_residual_diag.png`, `09_valid_compare.csv`, `10_test_metrics.csv`, `summary.csv`.

## 테스트

```bash
python -m pytest -q tests
```

## 주의

- 진료건수는 진료 '건수'이므로 환자 수나 발생률로 해석하지 않는다.
- 2024년은 8월까지이므로 연도 비교는 1~8월로 맞춘다.
- 서버 접속 정보(`~/.dbenv`, 비밀번호, 키)와 데이터 CSV 는 이 공개 저장소에 올리지 않는다.
