# 5차 팀프로젝트 · 전국 4대 질환 진료건수 시계열 분석 (월별 · 24개월 예측)

국민건강보험공단(NHIS) 전국 일별 진료건수(2014-01-01 ~ 2024-08-31, 3,896일)를 **월별 합계(128개월)** 로 집계해
**감기 · 눈병 · 천식 · 피부염** 의 계절성, 진료일수·공휴일 효과, 구조 변화를 분석하고 **24개월 앞 예측** 성능을 비교한다.
네 명의 질환 담당자가 **같은 템플릿, 같은 분할, 같은 지표**로 작업하고 팀장이 결과를 합친다.

## 폴더 구성

```
project_Python_timeserise/
├── notebooks/00_template.ipynb   # 공통 분석 템플릿 (DISEASE 한 줄만 바꿔서 사용, 실행 결과 없이 보관)
├── notebooks/10_var_varmax_es.ipynb  # 4개 질환 동시 분석: VAR·VARMA·VARMAX·SES·HWES (팀장)
├── src/
│   ├── nhis_ts.py                # 공통 상수·함수 (검증, 월별 집계, 분할, 외생변수, 지표, 예측, 롤링 원점 검증, 검정, 저장)
│   ├── nhis_mv.py                # 다변량·지수평활 (VAR/VARX, VARMA/VARMAX, SES/HWES, 차분 역변환)
│   └── synthetic.py              # 테스트용 합성 데이터 (실제 테이블과 같은 24열)
├── scripts/
│   ├── run_notebook.py           # 템플릿을 질환별로 처음부터 끝까지 실행
│   └── make_synthetic_data.py    # 합성 데이터 CSV 생성
├── tests/                        # pytest (단위 테스트 + 노트북 전체 실행 스모크 테스트)
├── docs/report_template.md       # 질환별 보고서 작성 양식 (4차 형식)
├── results/<slug>/               # 실행 시 자동 생성 (저장소에는 올리지 않음)
├── requirements.txt              # 최소 버전 / requirements-lock.txt: 검증한 정확한 버전
├── Dockerfile, Makefile, pyproject.toml, .github/workflows/tests.yml
└── SECURITY.md                   # 공개 저장소 보안 규칙
```

| 질환 | DISEASE | 대상 열 | EDA 전용 구간 열 | 결과 폴더 |
|---|---|---|---|---|
| 감기 | `"감기"` | `감기진료건수` | `cold_phase_eda` | `results/cold` |
| 눈병 | `"눈병"` | `눈병진료건수` | `eye_phase_eda` | `results/eye` |
| 천식 | `"천식"` | `천식진료건수` | `asthma_phase_eda` | `results/asthma` |
| 피부염 | `"피부염"` | `피부염진료건수` | `dermatitis_phase_eda` | `results/dermatitis` |

## 공용 서버에서 시작하기

공용 Jupyter 커널은 **외부망이 막혀 있어** 노트북 안에서 `git clone`·`pip install` 이 안 된다.
SSH 셸에서 저장소를 받은 뒤 Jupyter 작업 폴더로 복사한다. `<본인계정>` 은 서버 로그인 계정명이다.

```bash
# 1) SSH 로 서버 접속 후, 내 홈에 저장소 받기
cd ~
git clone https://github.com/Jaesoon546/project_Python_timeserise.git

# 2) Jupyter 작업 폴더로 복사하고 소유자를 커널 계정(p3-room)으로 변경
sudo cp -r ~/project_Python_timeserise /var/lib/p3-room/work/<본인계정>/
sudo chown -R p3-room:p3-room /var/lib/p3-room/work/<본인계정>/project_Python_timeserise
```

3. Jupyter 에서 `project_Python_timeserise/notebooks/00_template.ipynb` 를 열어
   **다른 이름으로 저장**: `<slug>_analysis.ipynb` (예: `cold_analysis.ipynb`). 템플릿 원본은 고치지 않는다.
4. **0. 설정** 셀의 `DISEASE` 를 본인 질환으로 바꾸고 위에서부터 실행한다.
   데이터는 `%run /usr/local/share/p3/nhis.py` → `load_nhis()` 로 자동으로 읽는다.
   0장의 `check_environment()` 표에서 통과가 아닌 라이브러리가 있으면 팀장에게 설치를 요청한다.
5. ✍️ 칸에 해석을 직접 쓴다. 차분(6장 `D_SEASONAL`, `D_REGULAR`)과 후보 목록(7장 `CANDIDATES`)은 본인 분석에 맞게 고친다.

**공통 코드가 갱신됐을 때** (본인 노트북은 덮어쓰지 않도록 공통 파일만 복사)

```bash
cd ~/project_Python_timeserise && git pull
W=/var/lib/p3-room/work/<본인계정>/project_Python_timeserise
sudo cp -r src scripts tests README.md "$W"/
sudo cp notebooks/00_template.ipynb "$W"/notebooks/
sudo chown -R p3-room:p3-room "$W"
```

그다음 Jupyter 에서 **Kernel → Restart** 후 다시 실행한다
(템플릿 0장은 `importlib.reload` 로 최신 모듈을 다시 읽지만, 재시작이 가장 확실하다).

**서버 밖(로컬·Colab)** 에서는 `LOCAL_CSV = "NHIS_national_ready.csv"` 처럼 경로를 지정한다. CSV 는 저장소에 올리지 않는다.

## 템플릿 구성

| 장 | 내용 | 주요 함수 |
|---|---|---|
| 1 | 로딩·검증 (3896×24, 날짜 연속, 결측·음수) → 월별 집계(128개월, 진료일수 등) + 예외 테스트 | `nt.prepare`, `nt.validate`, `nt.to_monthly` |
| 2 | EDA: 월별 추이, 연도별(1~8월 맞춤), 연도×월·분기·요일, 공휴일·진료일수 효과, 구조변화 구간 | `nt.make_exog` (일별) |
| 3 | 분해: STL(주기 12), 계절성·추세 강도, 분기별 계절 성분 | `statsmodels STL` |
| 4 | 학습·검증·테스트 분할 (80·24·24개월) | `nt.split`, `nt.make_exog_monthly` |
| 5 | 정상성: 원본·d=1·D=1(12)·복합 차분의 ADF·KPSS | `nt.stationarity_table` |
| 6 | ACF·PACF (계절 시차 12·24·36, 분기 간격 3·6·9 표시) | `plot_acf`, `plot_pacf` |
| 7 | 계절 표현 선택(분기 더미 vs 푸리에 K), 기준(전년 같은 달) vs SARIMA·SARIMAX·음이항 회귀, 검증 구간 비교 + 롤링 원점 3회 보조 검증 | `nt.select_fourier_k`, `nt.compare_candidates`, `nt.fit_negbin`, `nt.rolling_origin_cv` |
| 8 | 최종 모형 학습+검증 재적합, 테스트 24개월 한 번에 예측, 95% 구간, 1~12·13~24개월 오차, 분기별 오차 | `nt.rolling_forecast`, `nt.metrics_by_horizon` |
| 9 | 잔차 진단: Ljung–Box(12·24), Jarque–Bera, 진단 그림 | `nt.residual_tests` |
| 10 | 팀 취합용 `summary.csv` 저장 | `nt.save_table` |
| 11 | 보고서 작성 칸 (4차 형식: 알고리즘·복잡도, 사용 함수, 예외처리·검증, 결과 해석, 한계·개선) | |

## 팀 공통 기준 (12/17 확정)

`src/nhis_ts.py` 상단 상수로 고정되어 있다. 바꿀 때는 팀 합의 후 이 파일만 고쳐서 네 명이 같이 쓴다.

| 항목 | 기준 | 이유 |
|---|---|---|
| 분석 단위 | 월별 합계, 2014-01 ~ 2024-08 (128개월) | 기획 목표가 2년 앞 예측. 모든 달이 완전하고, 분기 계절성은 분기 더미로 직접 넣는다 |
| 학습 | 2014-01 ~ 2020-08 (80개월) | 차분·차수·외생변수 선택은 학습·검증 안에서만 |
| 검증 | 2020-09 ~ 2022-08 (24개월) | 모형 선택. 대부분 방역기간과 겹치므로 아래 롤링 원점 검증을 함께 본다 |
| 롤링 원점 검증 (보조) | 원점 2018-08 · 2019-08 · 2020-08, 각 24개월 예측 평균 | 한 구간(코로나 시기) 결과에 모형 선택이 좌우되는 것을 막는다. 모든 예측이 2022-08 이전에 끝나 테스트와 겹치지 않음 |
| 테스트 | 2022-09 ~ 2024-08 (24개월) | 마지막 2년. 겨울·여름 정점이 각각 두 번 들어가고 방역 해제 후 회복기 예측력을 본다. **한 번만 평가** |
| 예측 방식 | 원점에서 24개월 앞까지 한 번에 (중간 실제값 미사용) | 기획 목표 그대로 평가. 1~12개월과 13~24개월 오차를 나눠서도 본다 |
| 비교 기준 | 원점 직전 12개월 값을 2년 반복 (계절 나이브) | 원점까지의 정보만 쓰는 가장 단순한 계절 예측. `shift(12)` 는 13~24개월째에 예측 구간 실제값을 쓰게 되어 쓰지 않는다 |
| 지표 | MAE, RMSE, WAPE(%), **MASE** (분모 = 각 예측 원점의 적합 자료에서 구한 12개월 시차 평균 절대차) | 질환 간 규모 차이가 커서 MASE 로 비교 |
| 모델 척도 | log1p (평가는 원 척도) | 유행기 진폭이 수준에 비례하는 곱셈형 계절성 |
| 외생변수 | 분기 더미 Q2~Q4 (또는 연간 푸리에, 7-1 에서 검증으로 선택), 진료일수, 방역기간 더미 | 실현된 공휴일·방역 일정을 사용하면 사후 조건부 예측으로 구분한다. 계절 차분(D=1) 모형에는 계절 항을 넣지 않는다 (`exog_cols`) |
| 방역기간 더미 | 2020-02-23 ~ 2022-04-17 중 그 달 일수의 절반 이상이면 1 (2020-03 ~ 2022-04) | 정책 이력이다. 종료 전 원점에서 실제 종료일은 미래 정보다. |
| 방역 가정 | 예측 구간의 방역 더미는 원점 시점 상태 유지 (`nt.COVID_POLICY = "hold"`, `nt.policy_exog`) | 00 템플릿(검증·롤링·푸리에 선택·테스트)과 10번이 같은 규칙. 학습·재적합에는 실제값. `"actual"` 은 사후 민감도 비교용, 방역 제외는 `USE_COVID_DUMMY = False` |
| 정상성 검증 | **모든 후보**가 학습 구간에서 ① 외생 효과를 뺀 뒤 후보의 차분을 적용한 계열이 ADF(p<0.05)·KPSS(p≥0.05) 모두 정상, ② AR 특성근이 모두 단위원 밖. 통과한 후보만 최종 선택 | `nt.sarimax_diagnostics`·`nt.negbin_diagnostics`·`nt.pick_stationary`(템플릿), `mv.multivariate_diagnostics`(10번). SES·HWES 는 비정상 상태공간 모형이라 해당 없음. Ljung–Box 는 표시용 |

일별 함수(`make_exog`, `seasonal_naive`, `DAILY_*` 상수)는 EDA 와 다변량 노트북용으로 남아 있다.

**금지:** `*_phase_eda` 4개 열은 테스트 기간을 포함한 전체 관측값으로 만든 변수라 **EDA 에서만** 쓴다.
`make_exog`·`make_exog_monthly` 는 이 열들을 넣지 않으며, 넣으면 assert 로 멈춘다.

## 다변량·지수평활 노트북 (`10_var_varmax_es.ipynb`)

네 질환을 한꺼번에 다루는 VAR 계열(VAR, VARX, VARMA, VARMAX)과 지수평활(SES, HWES)을 **팀 공통 월별 기준**으로 평가한다.
월 합계, 학습 2014-01~2020-08(80개월) / 검증 2020-09~2022-08(24개월) / 테스트 2022-09~2024-08(24개월), 원점에서 24개월을 한 번에 예측,
기준 = 전년 같은 달 반복, 주 지표 MASE(m=12). 보조로 롤링 원점(2018-08·2019-08·2020-08) 검증을 함께 본다.
결과는 `results/multivariate/` 에 저장되고 `summary.csv` 는 질환별 템플릿과 같은 열 이름(+`계열`)이라 팀장 취합 코드에 그대로 들어간다.

| 장 | 내용 | 주요 결과 파일 |
|---|---|---|
| 0–1 | 설정, 환경 점검, 로딩·월별 집계·검증, 예외 테스트 (결측, 행 누락, 불완전한 달, 잘못된 차분, 불연속 평가 구간, phase_eda 누수) | |
| 2 | 다변량 EDA: 수준, 상관, 교차상관, 달력 효과(공휴일·진료일수), 구조변화(EDA 전용) | `01_levels.png` `02_corr.png` `03_ccf.png` `04_calendar_effect.csv` |
| 3 | 분할 (팀 공통) | `05_split.csv` |
| 4 | 정상성 ADF·KPSS (원본, 1차, 계절, 복합 차분) | `06_stationarity.csv` |
| 5 | VAR 차수 선택, 그랜저 인과(계절차분 VAR / VARX), 요한센 공적분 | `07_var_order.*` `08_granger.*` `09_johansen.csv` |
| 6 | 후보 정의 (VAR 2, VARX 4, VARMA 2, VARMAX 2, SES, HWES 2) | |
| 7 | 검증 비교, 롤링 원점 검증, 계열별 1개 선택 | `10_candidates.csv` `11_valid.csv` `12_rolling_origin_cv.csv` `13_selected.csv` |
| 8 | 충격반응(IRF)·분산분해(FEVD) | `14_irf.png` `14_fevd.csv` |
| 9 | 테스트 1회 평가 (학습+검증으로 재적합), 95% 구간 포함률, 지평별(1~12, 13~24개월) | `15_test*.csv` `16_test_by_horizon.csv` `17_test_forecast.png` |
| 10 | 잔차 진단 (Ljung–Box, 다변량 포트맨토, 정규성) | `18_residual_*` |
| 11–12 | 팀 취합 summary, 보고서 칸 (알고리즘·복잡도, 사용 함수, 검증, 해석, 한계) | `summary.csv` |

실행 시간은 4코어 기준 약 10분이며 대부분이 VARMAX(1,1) 최우추정(약 3분)과 롤링 원점 재적합이다. 빠르게 확인할 때는 0장에서 `RUN_VARMA = False` (약 1분).
학습 80개월에 4변량이라 VARMA 차수는 (1,0)·(1,1) 로 제한했다. VARMA 우도는 봉우리가 여러 개라 라이브러리 버전에 따라
다른 국소해에 빠질 수 있어, `mv.fit_varmax` 는 여러 최적화 경로와 VARMAX(p,0) 해에서의 재시작을 시도하고 로그우도가 가장 큰 해를 고른다.

## 결과 취합 (팀장)

각자 `results/<slug>/summary.csv` 가 생기면 아래로 한 표를 만든다.

```python
import glob, pandas as pd
summary = pd.concat(pd.read_csv(p, encoding="utf-8-sig") for p in glob.glob("results/*/summary.csv"))
summary.sort_values("테스트 MASE")
```

결과 파일 이름은 모두 같다: `01_trend.png` … `14_residual_diag.png`, `09_valid_compare.csv`, `09a_seasonal_terms.csv`, `09b_rolling_origin_cv.csv`, `10_test_metrics.csv`, `10a_test_by_horizon.csv`, `summary.csv`.

## 재현과 테스트

```bash
pip install -r requirements.txt          # 또는 정확한 버전: requirements-lock.txt
make test                                 # 빠른 단위 테스트 (python -m pytest -q -m "not slow")
make test-all                             # 합성 데이터로 템플릿 전체 실행까지 (약 1분)
make run DISEASE=감기 CSV=NHIS_national_ready.csv   # 실제 데이터로 템플릿 일괄 실행
docker build -t nhis-ts . && docker run --rm nhis-ts   # 컨테이너에서 전체 테스트
```

- 테스트는 실제 데이터 없이 `src/synthetic.py` 의 합성 데이터(같은 24열 구조)로 돈다.
- 검증 범위: 날짜 자료형(문자열·date·datetime64[s/ms/ns]·타임존), 결측·음수·중복·누락 거부, 분할 겹침, 누수 변수 차단,
  지표 계산값, 롤링 예측 날짜·예측구간, 잔차 검정, 후보 비교 예외, 스크립트 입력 오류, 템플릿 전체 실행.
- GitHub Actions 가 push 마다 Python 3.10 + pandas 2.2(서버와 같은 계열)와 Python 3.13 + 고정 버전 두 환경에서 실행한다.
- 모형 적합은 결정적(난수 없음)이라 같은 데이터·같은 버전이면 같은 결과가 나온다.

## 주의

- 진료건수는 진료 '건수'이므로 환자 수나 발생률로 해석하지 않는다.
- 2024년은 8월까지이므로 연도 비교는 1~8월로 맞춘다.
- 서버 접속 정보(`~/.dbenv`, 비밀번호, 키)와 데이터 CSV 는 이 공개 저장소에 올리지 않는다. 자세한 규칙은 [SECURITY.md](SECURITY.md).


## VAR 추가 검정 실행 (2026-12-18)

공용 Jupyter에서 [11_var_review.ipynb](notebooks/11_var_review.ipynb)를 연 뒤 커널을 재시작하고 전체 셀을 실행한다. 10번을 먼저 실행할 필요가 없다. 공용 서버는 nhis.py를 사용한다. 개인 실행은 NHIS_CSV 환경변수 또는 LOCAL_CSV에 CSV 절대경로를 지정한다. 새 의존성은 없다.

- [10번](notebooks/10_var_varmax_es.ipynb)은 기존 모형 비교와 테스트 기록에 사용한다. BIC 후보는 롤링 원점마다 차수를 다시 구한다. 12_rolling_origin_cv.csv의 lag가 실제 사용 차수다.
- [11번](notebooks/11_var_review.ipynb)은 2014.01~2022.08만 사용한다. 2018·2019·2020년 8월마다 24개월을 한 번에 예측한다. 결과는 results/var_review/에 표 13개와 그림 2개로 저장하며 기존 summary.csv를 덮어쓰지 않는다.
- scores는 원점별 MASE, 안정성, 12시차 다변량 잔차 검정, rolling은 세 원점 평균, by_disease는 질환별 오차다. actual은 실제 방역 일정을 사용한 사후 조건부 비교다. hold는 원점 시점 상태 유지, omit은 방역 변수 제외다. 세 경우 모두 실제 월~토 비공휴일 수에 조건부다.
- stationarity와 johansen에서 I(1) 근거 및 공적분 순위를 확인한다. 보수적인 실행 기준으로 네 계열 모두 수준 ADF 비기각·KPSS 기각·구조 변화 허용 단위근 검정 비기각, 1차 차분 ADF 기각·KPSS 비기각, 시차 1~5에서 동일한 1~3 순위를 요구한다. 조건이 맞는 원점에서만 VECM을 적합한다. 세 원점 미만이면 평균을 비운다.
- roots, lb, granger, fevd24, fevd_range, girf로 해석의 제약을 확인한다. 안정성과 잔차 진단을 통과해도 인과관계가 입증되지는 않는다. loss_gap과 paired는 기준 대비 차이다. 두 비중첩 검증창으로 통계적 우월성을 주장할 수 없다.
- 테스트는 저장소 루트에서 `python -m pytest -q tests/test_var_review.py`로 실행한다. 합성 자료로 평가 기간 격리, 정책 시나리오, FEVD 계산과 입력 오류를 확인한다.

### 10번 검증과 보고 기준

- 2020년 8월에 알 수 있었던 방역 상태를 유지한 hold로 계열별 대표를 고른다. actual은 검증 24개월 중 20개월에 방역을 적용한 사후 비교다. omit은 방역 변수를 제외하고 재적합한다. `13_policy_sensitivity.csv`의 best는 각 가정·계열 안의 최저 검증 MASE다. BIC 후보의 실제 차수는 lag 열에서 확인한다. 11번은 K0 수준 VARX와 무추세·감쇠추세 HWES를 대조한다. VARMAX는 10번에만 있다.
- 진료일수는 월~토 중 비공휴일 수다. 공통 모듈은 `workdays = n_clinic_days - 25`로 변환한다. `n_workdays`는 월~금 기준 EDA 참고용이다. 모든 가정에서 실제 월~토 비공휴일 수를 쓰므로 당시에 미확정이었던 임시공휴일에는 조건부다.
- 보조 롤링에서는 원점마다 BIC를 다시 계산한다. 테스트에서는 검증 시 선택한 차수를 고정하고 104개월로 계수를 다시 추정한다. 방역은 2022년 8월 시점의 해제 상태를 유지한다.
- `15_mase_scales.csv`와 `summary.csv`에서 질환별 분모를 확인한다. 검증 80개월(68쌍), 테스트 104개월(92쌍)을 사용한다. 연차별 테스트도 전체 테스트와 분모가 같다. 방역기의 변동을 포함하면 분모가 커질 수 있다. 구간 간 MASE 하락만으로 개선을 판단하지 않는다.
- 앞선 분석에서 테스트가 이미 공개되었으므로 방역 가정을 수정한 결과는 재분석으로 표시한다. 이전 실행 결과와 혼용하지 않도록 실행마다 별도 NHIS_RESULTS 경로 사용을 권장한다.


## 질환별 SARIMAX 재현 · 공통 1~11장

| 질환 | 공용 Jupyter 노트북 | 후보 차수 | 계절 표현 |
|---|---|---|---|
| 감기 | [cold.ipynb](notebooks/sarimax/cold.ipynb) | (0,1,2)(1,0,0)₁₂ | 분기 더미와 계절 AR |
| 눈병 | [eye.ipynb](notebooks/sarimax/eye.ipynb) | (p,1,q)(0,1,1)₁₂ | 계절 차분과 계절 MA |
| 천식 | [asthma.ipynb](notebooks/sarimax/asthma.ipynb) | (0,1,3)(1,0,0)₁₂ | 분기 더미와 계절 AR |
| 피부염 | [dermatitis.ipynb](notebooks/sarimax/dermatitis.ipynb) | (p,1,q) | 분기 더미와 계절 AR 또는 연간 푸리에 K=1~3 |

1. 저장소 전체를 동기화한다. 각자 표의 노트북 하나만 열고 커널을 재시작한 뒤 전체 실행한다. 공용 서버에서는 LOCAL_CSV를 None으로 둔다. 개인 환경에서는 CSV 경로를 지정한다.
2. 1~6장에서 검증·집계, EDA, STL, 80/24/24개월 분할, ADF·KPSS, ACF·PACF를 확인한다. 전체 기간 EDA는 설명용이다.
3. 감기·천식은 기존 고정 사양을 재현한다. 눈병·피부염은 7장에서 공통 비교표와 별도로 `src/nhis_selection.py`의 후보를 평가한다. 기본 8개는 p=0~2, q=0~3, 합계 1~3이다. 피부염은 네 가지 계절 표현으로 32개를 유지한다.
   - 눈병은 기본 8개와 연속 시차 6개, 일부 시차만 추정하는 26개로 총 40개를 검토한다. AR 또는 MA에 표시된 대괄호는 실제 추정 시차다. 예를 들어 MA [1, 6]은 1개월과 6개월 전의 오차항만 사용한다. 계절 MA는 별도다. 후보군은 104개월 내 사전 탐색을 바탕으로 구성했다. 09_selection.csv에서 이전 선정 모형 (2,1,1)(0,1,1)₁₂와 원점별 결과를 비교할 수 있다.
   - 세 원점에서 수렴하고 24개월 예측과 MASE가 유효해야 한다. 80개월과 104개월 모두 ADF p<0.05, KPSS p≥0.05, AR·MA 근 절댓값>1.000001(해당 항이 있는 경우), 잔차 LB12·24 및 JB p≥0.05를 요구한다. 방역은 원점 상태를 유지한다.
   - 09_selection.csv에서 제외 사유와 원점별 점수를 확인한다. 적격 후보 중 검증 MASE 최소, 동률이면 세 원점 평균 최소를 선택한다. 전원 탈락 시 테스트를 보류한다. 후보군 구성과 진단에 104개월을 사용한 탐색이며 다중 비교 보정은 하지 않았다.
4. 8장에서 선정 모형을 104개월로 재적합해 24개월을 한 번에 예측하고 계절 나이브 및 음이항 회귀와 비교한다. 9장은 처음 13개 잔차를 제외하고 진단한다. 10~11장에서 summary.csv와 report.md를 확인한다.
5. 결과는 results/sarimax_runs/<UTC 실행시각>/<질환 slug>/에 저장된다. 팀 취합 시 질환별로 검토한 실행 한 건씩만 사용한다. 진단 통과와 기준 대비 개선을 구분하고 테스트를 바탕으로 재선정하지 않는다.

공통 실행 함수는 src/nhis_disease.py에 있다. 저장소 루트에서 `python -m pytest -q tests/test_nhis_disease.py`로 노트북 구조, 방역 상태 고정, 외생 열, 예측 날짜를 점검한다.
