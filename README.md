# 5차 팀프로젝트 · 전국 4대 질환 진료건수 시계열 분석 (월별 · 24개월 예측)

국민건강보험공단(NHIS) 전국 일별 진료건수(2014-01-01 ~ 2024-08-31, 3,896일)를 **월별 합계(128개월)** 로 집계해
**감기 · 눈병 · 천식 · 피부염** 의 계절성, 진료일수·공휴일 효과, 구조 변화를 분석하고 **24개월 앞 예측** 성능을 비교한다.
네 명의 질환 담당자가 **같은 템플릿, 같은 분할, 같은 지표**로 작업하고 팀장이 결과를 합친다.


## 제출 기준 실행본 (먼저 볼 파일)

같은 질환을 다룬 노트북이 단계별로 여러 개 있다. **채점·보고서에는 아래 표의 최종본만 사용**하고, 나머지는 이전 단계 기록으로 보존한다.

| 담당 | 최종 실행본 | 결과 위치 | 이전 단계 기록 (보존만) |
|---|---|---|---|
| 감기 | [감기담당](notebooks/disease_review/감기담당.ipynb) | `results/disease_review/감기/<UTC>/` | sarimax/cold, NHIS_SARIMAX_check |
| 천식 | [천식담당](notebooks/disease_review/천식담당.ipynb) | `results/disease_review/천식/<UTC>/` | sarimax/asthma, NHIS_SARIMAX_check |
| 눈병 | [눈병담당](notebooks/disease_review/눈병담당.ipynb) | `results/disease_review/눈병/<UTC>/` | sarimax/eye, NHIS_SARIMAX_check |
| 피부염 | [피부염담당](notebooks/disease_review/피부염담당.ipynb) | `results/disease_review/피부염/<UTC>/` | sarimax/dermatitis, NHIS_SARIMAX_check |
| 다변량·지수평활 (팀장) | [10번](notebooks/10_var_varmax_es.ipynb), [12번](notebooks/12_multivariate_comparison.ipynb) | `results/multivariate/`, `results/audit/` | 11_var_review (10번으로 통합) |
| 질병 간 관계 | [13번](notebooks/13_cold_eye.ipynb), [14번](notebooks/14_cold_asthma.ipynb) | `results/audit/` | |

질환별 최종본 4개는 모두 `src/disease_stages.py`의 같은 10단계(`Analysis`)를 호출하며, 담당별 차이는 `src/disease_review.py`의 `specs()` 후보 목록에만 있다. 실행 방법·산출 파일·검산 명령은 [질병담당 안내](notebooks/disease_review/README.md)에 있다.

```bash
make review-check    # 서버 사전 점검: 패키지, 자료 로딩, 결과 폴더 쓰기 권한 (모형 적합 없음)
make review          # 4개 질환을 같은 UTC 시각 폴더로 일괄 실행 → results/disease_review/summary_<UTC>.csv
python notebooks/disease_review/run.py --verify results/disease_review/감기/<UTC>   # 저장 결과 재검산
```

## 팀 공통 검증과 다변량 분석

[10단계 제출 기준과 실행 방법](docs/team_audit.md)에서 질환별 결과 연결, 검증 지표, 실패 처리와 100점 평가 증빙을 확인한다.

| 실행본 | 목적 | 확인할 결과 |
|---|---|---|
| [10번](notebooks/10_var_varmax_es.ipynb) | 초기 후보와 11번 검토 통합 | 13_selected, 15_predictions, 15_test |
| [12번](notebooks/12_multivariate_comparison.ipynb) | 4변량 비교 및 계수 축소 | paths, scores, diagnostics, search_counts, shrink_counts |
| [13번](notebooks/13_cold_eye.ipynb) | 감기·눈병 희소 VARX | eligible_cv, ranking, sensitivity |
| [14번](notebooks/14_cold_asthma.ipynb) | 감기·천식 베이지안 VARX | eligible_cv, ranking, sensitivity |

공용 서버의 저장소 루트에서 `python scripts/audit_project.py --profile all`로 네 실행본을 순차 검증한다. 두 조합만 다시 확인할 때는 `--profile pairs`를 쓴다. 13·14번은 고정 사양 재검증이며 별도로 원점별 후보 선택 민감도를 계산한다. 결과는 results/audit 아래에 저장한다.

초기 잔차 상관 → 계절·방역·시차 확장 → 계수 축소 → 두 질환씩 분리 → 단독 ARX 비교 순으로 검토했다. 두 조합은 관계 분석용으로 유지한다. 감기 단독 모형 교체는 보류했다.

## 샘플 자료로 바로 실행하기 (서버 자료 없이)

```bash
pip install -r requirements-lock.txt
python scripts/run_sample.py        # 또는 make sample, 약 15초
```

`tests/sample_monthly.csv`는 `src/synthetic.py`로 만든 **합성** 월별 자료(128개월, 실제 진료건수와 무관)다. 스크립트는 이 파일이 생성기 결과와 같은지 먼저 대조한 뒤 ① 80·24·24 분할 ② 12번 비교(4원점, 상태공간 VARMAX 제외) ③ 저장 경로로 MASE 재계산 ④ 13·14번 2변량 고정 사양 3원점 예측 ⑤ 경계 입력 5종 거부를 실행하고, `results/sample/`에 CSV와 `manifest.json`(버전·SHA-256)을 남긴다. 실제 자료는 `--csv 경로 --out results/actual`로 지정한다. 실행에 걸리는 시간은 환경에 따라 달라진다.

- `PASS`는 5개 모형 × 4질환 × 4원점의 MASE 80건을 대조하고 두 조합 예측 12건과 오류 사례 5건을 확인한 경우다.
- `PASS_WITH_WARNINGS`는 일부 적합이 제외된 상태다. 남은 원점도 검산한다. manifest.json의 skipped와 pairs_ok, diagnostics.csv와 pairs.csv의 사유를 확인한다.
- `FAIL`은 필수 기준 누락, 경로 불일치 또는 실행 오류다. 종료 코드는 0이 아니다. RUNNING 상태나 이전 실행의 파일은 제출에 쓰지 않는다.
- 보고서 3·6장에 사용한 STL.csv와 ACF_PACF.csv는 최초 80개월로 계산한다. levels.csv는 104개월 추이, annual.csv는 2022년 8월 원점의 연차별 MASE와 같은 질환·연차의 계절 나이브 대비 개선율이다. 기준 오차 0이면 개선율은 공란이다. 합성 자료는 실행 확인에만 쓴다.
- 이 명령은 상태공간 VARMAX, 999회 모의 검정과 중첩 평가를 생략한다. 전체 절차는 [공통 검증 안내](docs/team_audit.md)를 따른다.

## 폴더 구성

```
project_Python_timeserise/
├── notebooks/
│   ├── 00_template.ipynb            # 공통 분석 템플릿 (DISEASE 한 줄만 바꿔서 사용, 실행 결과 없이 보관)
│   ├── 10_var_varmax_es.ipynb       # 4개 질환 동시 분석: VAR·VARMA·VARMAX·SES·HWES (11번 검토 통합)
│   ├── 11_var_review.ipynb          # 10번으로 이동 안내만 남김
│   ├── 12_multivariate_comparison.ipynb  # 4변량 ARX·VARX 비교, 사양 탐색, 계수 축소
│   ├── 13_cold_eye.ipynb            # 감기·눈병 희소 VARX
│   ├── 14_cold_asthma.ipynb         # 감기·천식 베이지안 VARX
│   ├── NHIS_SARIMAX_check.ipynb     # 질환별 SARIMAX 점검 (이전 단계 기록)
│   ├── sarimax/{cold,eye,asthma,dermatitis}.ipynb  # 질환별 SARIMAX 1~11장 (이전 단계 기록)
│   └── disease_review/              # ★ 질환별 최종 실행본: 감기·천식·눈병·피부염담당.ipynb, run.py(일괄 실행·점검·검산), README.md
├── src/
│   ├── nhis_ts.py                   # 공통 상수·함수 (검증, 월별 집계, 분할, 외생변수, 지표, 롤링 원점, 검정, 저장)
│   ├── nhis_mv.py                   # 다변량·지수평활 (VAR/VARX, VARMA/VARMAX, SES/HWES, 진단)
│   ├── mv_pipeline.py               # 10번: 원점별 후보 검정, 선정, 역차분과 예측구간
│   ├── var_review.py                # 10번 7-3 심화 검정
│   ├── mv_comparison.py             # 12번: 질환별 단변량·다변량 비교
│   ├── mv_search.py, mv_shrink.py   # 12번: 사양 탐색, 희소·베이지안·제한 축소
│   ├── mv_pairs.py, mv_pair_mc.py, pair_audit.py  # 13·14번: 2변량 적합, 모의 검정, 검산
│   ├── rolling_audit.py, audit_evidence.py        # 중첩 시계열 검증, 팀원 결과 검산
│   ├── nhis_disease.py, nhis_selection.py, nhis_eye.py  # 질환별 SARIMAX 공통 실행·후보
│   ├── disease_stages.py            # 질환별 최종본 공통 10단계 (Analysis: 로딩→EDA→…→요약 저장)
│   ├── disease_review.py            # 담당별 후보(specs)·원점 검증·진단 판정·채점·12번 대조
│   ├── eye_backtest.py              # 눈병 중첩 검증 (외부 원점 56·68·80, 내부 창 1·3·5개)
│   └── synthetic.py                 # 테스트용 합성 데이터 (실제 테이블과 같은 24열)
├── scripts/
│   ├── run_notebook.py              # 템플릿을 질환별로 처음부터 끝까지 실행
│   ├── run_cells.py                 # 노트북 코드 셀을 별도 프로세스에서 순차 실행
│   ├── audit_project.py             # 10·12·13·14번과 팀원 노트북 일괄 검증 (docs/team_audit.md)
│   ├── run_sample.py                # 합성 샘플로 다변량 흐름 전체 실행·검산 (make sample)
│   └── make_synthetic_data.py       # 합성 데이터 CSV 생성
├── tests/                           # pytest (단위·경계 입력 테스트, 노트북 스모크) + sample_monthly.csv(합성)
├── docs/                            # report_template, team_audit, bivariate, mv_search, mv_shrink, eye_methods
├── results/                         # 실행 시 자동 생성 (저장소에는 올리지 않음)
├── requirements.txt                 # 최소 버전 / requirements-lock.txt: 검증한 정확한 버전
├── Dockerfile, Makefile, pyproject.toml, .github/workflows/tests.yml
└── SECURITY.md                      # 공개 저장소 보안 규칙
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
[10번 통합 노트북](notebooks/10_var_varmax_es.ipynb) 하나만 전체 실행한다. 11번은 이동 안내만 남겼다. 기본 결과 위치는 `results/multivariate/`이며 이전 파일이 있으면 `results/mv_runs/<UTC 실행시각>/multivariate/`에 저장한다. 취합 시 노트북 마지막에 표시된 경로의 summary.csv 한 건을 사용한다.

| 장 | 내용 | 주요 결과 파일 |
|---|---|---|
| 0–1 | 설정, 환경 점검, 로딩·월별 집계·검증, 예외 테스트 (결측, 행 누락, 불완전한 달, 잘못된 차분, 불연속 평가 구간, phase_eda 누수) | |
| 2 | 다변량 EDA: 수준, 상관, 교차상관, 달력 효과(공휴일·진료일수), 구조변화(EDA 전용) | `01_levels.png` `02_corr.png` `03_ccf.png` `04_calendar_effect.csv` |
| 3 | 분할 (팀 공통) | `05_split.csv` |
| 4 | 정상성 ADF·KPSS (원본, 1차, 계절, 복합 차분) | `06_stationarity.csv` |
| 5 | VAR 차수 선택, 그랜저 인과(계절차분 VAR / VARX), 요한센 공적분 | `07_var_order.*` `08_granger.*` `09_johansen.csv` |
| 6 | 후보 정의 (VAR 4, VARX 15, VARMA 2, VARMAX 2, SES, HWES 2) | |
| 7 | 검증 비교, 롤링 원점 검증, 계열별 적격 후보 선택 | `10_candidates.csv` `11_valid.csv` `12_rolling_origin_cv.csv` `13_selected.csv` |
| 7-3 | 기존 11번의 구조변화·공적분·시나리오·순서 민감도 | `review/` 표 13개와 그림 2개 |
| 8 | 충격반응(IRF)·분산분해(FEVD) | `14_irf.png` `14_fevd.csv` |
| 9 | 기존 테스트 재평가 (학습+검증으로 재적합), 95% 구간 포함률, 지평별(1~12, 13~24개월) | `15_test*.csv` `16_test_by_horizon.csv` `17_test_forecast.png` |
| 10 | 잔차 진단 (Ljung–Box, 다변량 포트맨토, 정규성) | `18_residual_*` |
| 11–12 | 팀 취합 summary, 보고서 칸 (알고리즘·복잡도, 사용 함수, 검증, 해석, 한계) | `summary.csv` |

공용 서버에서 저장소 전체를 동기화하고 커널 재시작 후 실행한다. 개인 환경은 LOCAL_CSV 또는 NHIS_CSV를 사용한다. RUN_VARMA가 True여도 80개월 입력 검정에 실패한 VARMA·VARMAX는 최우추정을 생략한다. 수렴 실패와 제외 사유는 13_selected.csv에 기록한다.

## 결과 취합 (팀장)

다변량 분석을 여러 번 실행했다면 아래 예시에서 기존 multivariate 경로를 빼고 이번 실행의 summary.csv 경로를 지정한다.

각자 `results/<slug>/summary.csv` 가 생기면 아래로 한 표를 만든다.

```python
import glob, pandas as pd
summary = pd.concat(pd.read_csv(p, encoding="utf-8-sig") for p in glob.glob("results/*/summary.csv"))
summary.sort_values("테스트 MASE")
```

질환별 최종본(disease_review)은 `make review` 한 번으로 4개 질환을 실행하면 `results/disease_review/summary_<UTC>.csv` 통합표가 바로 생긴다. 질환별 폴더의 파일은 `01_environment` … `10_summary` 순서다.

00 템플릿 결과 파일 이름은 모두 같다: `01_trend.png` … `14_residual_diag.png`, `09_valid_compare.csv`, `09a_seasonal_terms.csv`, `09b_rolling_origin_cv.csv`, `10_test_metrics.csv`, `10a_test_by_horizon.csv`, `summary.csv`.

## 재현과 테스트

```bash
pip install -r requirements.txt          # 또는 정확한 버전: requirements-lock.txt
make test                                 # 빠른 단위 테스트 (python -m pytest -q -m "not slow")
make test-all                             # 합성 데이터로 템플릿 전체 실행까지 (약 1분)
make lint                                 # 문법·미사용 이름 검사 (ruff, pyflakes 규칙)
make run DISEASE=감기 CSV=NHIS_national_ready.csv   # 실제 데이터로 템플릿 일괄 실행
docker build -t nhis-ts . && docker run --rm nhis-ts   # 컨테이너에서 전체 테스트
```

- 테스트는 실제 데이터 없이 `src/synthetic.py` 의 합성 데이터(같은 24열 구조)로 돈다.
- 검증 범위: 날짜 자료형(문자열·date·datetime64[s/ms/ns]·타임존), 결측·음수·중복·누락 거부, 분할 겹침, 누수 변수 차단,
  지표 계산값, 롤링 예측 날짜·예측구간, 잔차 검정, 후보 비교 예외, 스크립트 입력 오류, 템플릿 전체 실행.
- GitHub Actions 가 push 마다 린트(ruff)와, Python 3.10 + pandas 2.2(서버와 같은 계열)·Python 3.13 + 고정 버전 두 환경의 pytest 를 실행한다.
- 모형 적합은 결정적(난수 없음)이라 같은 데이터·같은 버전이면 같은 결과가 나온다.

## 주의

- 진료건수는 진료 '건수'이므로 환자 수나 발생률로 해석하지 않는다.
- 2024년은 8월까지이므로 연도 비교는 1~8월로 맞춘다.
- 서버 접속 정보(`~/.dbenv`, 비밀번호, 키)와 데이터 CSV 는 이 공개 저장소에 올리지 않는다. 자세한 규칙은 [SECURITY.md](SECURITY.md).


## 통합 VAR 결과 해석

- 방역 정책은 각 원점 상태를 유지한다. 전환 전 상수 열은 삭제하고, 실제 진료일수에 조건부로 예측한다. 13_policy_sensitivity.csv의 actual은 사후 비교, omit은 방역·감쇠를 제외한 재적합이다. best는 가정별 단순 최저 오차, 최종선정은 적격 기준을 반영한 결과다.
- 1차 차분 VARX는 진료일수·방역·계절 항도 차분한다. K0은 분기, K1~4는 연간 푸리에 쌍 수다. 감쇠는 첫 방역 전환의 반감기를 3개월로 가정한다. 혼합 차분은 감기·눈병·천식에 계절 및 일반 차분을, 피부염에 계절 차분만 적용한다.
- 원점마다 BIC를 다시 선택하고 104개월 재적합에도 같은 규칙을 적용한다. 10_input_tests.csv는 입력 검정, 10_candidates.csv는 원점별 안정성·잔차·오류, 13_selected.csv는 후보 전체와 선정 여부를 기록한다. 적격 조건은 80·104개월 진단과 세 원점 예측 완결성이다. 56·68개월 진단은 보조로 보고한다. 검증 평균 MASE가 최소인 후보를 선택하며 동률이면 롤링 평균을 쓴다. 지수평활에는 정상성 기준을 적용하지 않는다.
- 검증과 테스트의 MASE 분모는 각각 80·104개월 이력의 전년 동월 절대차 평균이다. 연차별 분모도 104개월을 쓴다. 15_mase_scales.csv, 15_refit.csv, 15_predictions.csv와 report.md를 함께 확인한다. 95% 구간은 달력·모수 고정 조건이며 VAR은 역차분 후 공분산을 누적한다. 계절차분 VARMA는 첫 12개월만 구간을 제공한다.
- 7-3의 K0~3 수준 대조군과 8장의 선정 모형은 구분한다. FEVD는 12개월 시계의 24가지 변수 순서다. 자기상관이 남으면 충격반응과 선행 관계는 탐색적 결과다. 적격 VAR·VARX가 없으면 8장을 건너뛰고 나머지 평가를 계속한다.
- 기존 평가 기간을 이미 확인했고 차분·푸리에 후보도 앞 104개월에서 탐색했다. 검증창은 겹치며 독립적인 성능 확인에는 새 기간이 필요하다. 합성 자료 검사는 `python -m pytest -q tests/test_nhis_mv.py tests/test_var_review.py tests/test_mv_pipeline.py`로 실행한다.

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



## 12번 질환별 비교 분석

[12_multivariate_comparison.ipynb](notebooks/12_multivariate_comparison.ipynb)는 10번과 독립적으로 실행한다. 공용 Jupyter에서 커널 재시작 후 전체 실행한다. 서버 밖에서는 LOCAL_CSV 또는 NHIS_CSV에 같은 전국 일별 CSV 경로를 지정한다. CPU 사용량이 큰 상태공간 모형은 RUN_STATE=False로 생략할 수 있다. 수렴 실패가 있으면 diagnostics.csv에서 해당 원점과 모형을 확인한다.

| 질문 | 비교 | 고정 조건 |
|---|---|---|
| 외생변수 묶음이 도움이 되는가? | AR → ARX, VAR → VARX | 같은 시차와 로그 1차 차분 |
| 다른 질환의 과거 정보가 유용한가? | AR → VAR, ARX → VARX | 동일한 조건부 최소제곱. 다른 질환의 1개월 전 변화량만 추가 |
| MA항의 기여가 있는가? | VARMAX(1,0) → VARMAX(1,1) | 두 모형 모두 학습 기준 표준화, 상태공간 최우추정 |
| 기존 질환별 사양과 어떤 차이가 있는가? | 질환별 고정 → VARX | 동일한 원점·평가 구간. 변환과 차수가 달라 원인 분리는 불가 |

원점별 직전 12개월 반복, SES, 무추세·감쇠추세 HWES도 평가한다. AR 계열은 시차 1로 고정하고 X가 있으면 푸리에 4쌍, 진료일수, 방역 상태의 1차 차분을 쓴다. 미래 방역은 원점 상태로 유지한다. 실제 달력에 조건부다. 10번의 검증에서 선택한 구조를 모든 원점에서 재평가하므로 초기 원점의 성적도 사후 비교다. 이전에 관측한 테스트로 선택을 바꾸지 않는다.

결과는 `results/mv_comparison/<UTC 실행시각>/`에 저장한다. summary.csv는 모형별 MASE, comparisons.csv는 기준 대비 오차 감소량과 개선율, scores.csv는 연차별 지표, paths.csv는 월별 예측, diagnostics.csv는 진단 및 제외 사유, coefficients.csv는 시차 행렬이다. 세 원점 중 하나라도 빠지면 롤링 평균은 공란이다. 이 폴더는 10번의 취합표와 분리한다.

- 개선율이 양수이면 오른쪽 모형의 MASE가 더 작다. 2020년 8월 검증은 세 원점에 포함되고 검증창이 겹치므로 별도의 독립 검정으로 간주하지 않는다.
- 비교 목적상 정상성·잔차 미충족 사양도 진단 표시와 함께 평가한다. 수렴 실패, 비유한 예측, 음수 예측은 제외한다. VARMAX는 식별 문제와 국소해 가능성이 있어 수렴 여부만으로 적합성을 주장할 수 없다. 시차 행렬의 행은 목표 질환, 열은 전월 정보를 제공하는 질환이다.
- 고정 사양의 차분과 외생변수는 12번 3장에 기록했다. 팀원이 제출한 개별 산출물을 읽어 합치는 과정과 구분한다. 회귀검사는 `python -m pytest -q tests/test_mv_comparison.py`로 실행한다.
