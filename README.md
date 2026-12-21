# 5차 팀프로젝트 · 전국 4대 질환 진료건수 시계열 분석 (월별 · 24개월 예측)

국민건강보험공단(NHIS) 전국 일별 진료건수(2014-01-01 ~ 2024-08-31, 3,896일)를 **월별 합계(128개월)** 로 집계해
**감기 · 눈병 · 천식 · 피부염** 의 계절성, 진료일수·공휴일 효과, 구조 변화를 분석하고 **24개월 앞 예측** 성능을 비교한다.
네 명의 질환 담당자가 **같은 10단계, 같은 분할, 같은 지표**로 작업하고 팀장이 결과를 합친다.

## 제출 실행본

저장소의 노트북은 아래 8개가 전부다. 이전 단계의 공통 템플릿(00), 질환별 SARIMAX 탐색(sarimax/), SARIMAX 점검, 11번 안내 노트북은 2026-12-21에 폐기했다. 기록은 커밋 `5e35722`까지의 이력에 남아 있다.

| 담당 | 실행본 | 결과 위치 |
|---|---|---|
| 감기 | [감기담당](notebooks/disease_review/감기담당.ipynb) | `results/disease_review/감기/<UTC>/` |
| 천식 | [천식담당](notebooks/disease_review/천식담당.ipynb) | `results/disease_review/천식/<UTC>/` |
| 눈병 | [눈병담당](notebooks/disease_review/눈병담당.ipynb) | `results/disease_review/눈병/<UTC>/` |
| 피부염 | [피부염담당](notebooks/disease_review/피부염담당.ipynb) | `results/disease_review/피부염/<UTC>/` |
| 다변량·지수평활 (팀장) | [10번](notebooks/10_var_varmax_es.ipynb), [12번](notebooks/12_multivariate_comparison.ipynb) | `results/multivariate/`, `results/mv_comparison/` |
| 질병 간 관계 | [13번](notebooks/13_cold_eye.ipynb), [14번](notebooks/14_cold_asthma.ipynb) | `results/audit/` |

8개 노트북에는 2026-12-21 공용 서버에서 커널 재시작 후 위에서부터 한 번에 실행한 결과가 저장되어 있다(통합표 `summary_20261221T072152_580242Z`). 공개 저장소이므로 출력의 서버 작업 경로는 `<저장소>`로 바꿨고, `tests/test_notebook_outputs.py`가 실행 순서, 오류 출력, 서버 경로·접속 정보 노출을 검사한다. 다시 실행해 올릴 때도 같은 규칙을 따른다.

질환별 실행본 4개는 모두 `src/disease_stages.py`의 같은 10단계(`Analysis`)를 호출하며, 담당별 차이는 `src/disease_review.py`의 `specs()` 후보 목록에만 있다. 실행 방법·산출 파일·검산 명령은 [질병담당 안내](notebooks/disease_review/README.md)에 있다.

## 공용 서버에서 실행하기

공용 Jupyter 커널은 **외부망이 막혀 있어** 노트북 안에서 `git clone`·`pip install` 이 안 된다. SSH 셸에서 저장소를 받아 Jupyter 작업 폴더로 복사한 뒤, **Jupyter 터미널**(File → New → Terminal)에서 저장소 루트로 이동해 실행한다. Jupyter 터미널은 노트북 커널과 같은 계정·패키지·DB 접근을 쓴다. `<본인계정>` 은 서버 로그인 계정명이다.

```bash
# SSH: 최신 코드 받기와 복사
cd ~ && (git -C project_Python_timeserise pull || git clone https://github.com/Jaesoon546/project_Python_timeserise.git)
W=/var/lib/p3-room/work/<본인계정>/project_Python_timeserise
sudo rm -rf "$W/notebooks/sarimax" "$W/notebooks/00_template.ipynb" "$W/notebooks/11_var_review.ipynb" "$W/notebooks/NHIS_SARIMAX_check.ipynb"
sudo cp -r ~/project_Python_timeserise/. "$W"/ && sudo chown -R p3-room:p3-room "$W"

# Jupyter 터미널: 저장소 루트에서
cd /var/lib/p3-room/work/<본인계정>/project_Python_timeserise
make review-check    # 패키지, 자료 로딩(128개월), 결과 폴더 쓰기 권한 (모형 적합 없음)
make review          # 4개 질환 일괄 실행 → results/disease_review/summary_<UTC>.csv
python notebooks/disease_review/run.py --verify results/disease_review/감기/<UTC>   # 저장 결과 재검산
```

`make` 가 없으면 `python notebooks/disease_review/run.py --check` 와 `python notebooks/disease_review/run.py` 로 같은 일을 한다. 노트북으로 실행 결과를 남길 때는 각 질환 노트북을 열어 커널 재시작 후 전체 실행한다. 데이터는 `%run /usr/local/share/p3/nhis.py` → `load_nhis()` 로 자동으로 읽는다. 서버 밖(로컬·Colab)에서는 노트북 첫 셀의 `LOCAL_CSV` 또는 환경변수 `NHIS_CSV` 에 CSV 경로를 지정한다. CSV 는 저장소에 올리지 않는다.

그래프의 한글은 서버의 나눔 글꼴(`fonts-nanum`)을 쓴다. 없으면 경고가 나오며 `sudo apt install fonts-nanum` 후 커널을 재시작한다.

## 팀 공통 검증과 다변량 분석

[10단계 제출 기준과 실행 방법](docs/team_audit.md)에서 질환별 결과 연결, 검증 지표, 실패 처리와 100점 평가 증빙을 확인한다.

| 실행본 | 목적 | 확인할 결과 |
|---|---|---|
| [10번](notebooks/10_var_varmax_es.ipynb) | VAR·VARMA·VARMAX·SES·HWES 후보와 심화 검토 | 13_selected, 15_predictions, 15_test |
| [12번](notebooks/12_multivariate_comparison.ipynb) | 4변량 비교 및 계수 축소 | paths, scores, diagnostics, search_counts, shrink_counts |
| [13번](notebooks/13_cold_eye.ipynb) | 감기·눈병 희소 VARX | eligible_cv, ranking, sensitivity |
| [14번](notebooks/14_cold_asthma.ipynb) | 감기·천식 베이지안 VARX | eligible_cv, ranking, sensitivity |

공용 서버의 저장소 루트에서 `python scripts/audit_project.py --profile all`로 네 실행본을 순차 검증한다. 두 조합만 다시 확인할 때는 `--profile pairs`를 쓴다. 13·14번은 고정 사양 재검증이며 별도로 원점별 후보 선택 민감도를 계산한다. 결과는 results/audit 아래에 저장한다.

초기 잔차 상관 → 계절·방역·시차 확장 → 계수 축소 → 두 질환씩 분리 → 단독 ARX 비교 순으로 검토했다. 두 조합은 관계 분석용으로 유지한다. 감기 단독 모형 교체는 보류했다.

## 팀 공통 기준 (12/17 확정)

`src/nhis_ts.py` 상단 상수로 고정되어 있다. 바꿀 때는 팀 합의 후 이 파일만 고쳐서 네 명이 같이 쓴다.

| 항목 | 기준 | 이유 |
|---|---|---|
| 분석 단위 | 월별 합계, 2014-01 ~ 2024-08 (128개월) | 기획 목표가 2년 앞 예측. 모든 달이 완전하고, 분기 계절성은 분기 더미로 직접 넣는다 |
| 학습 | 2014-01 ~ 2020-08 (80개월) | 차분·차수·외생변수 선택은 학습·검증 안에서만 |
| 검증 | 2020-09 ~ 2022-08 (24개월) | 모형 선택. 대부분 방역기간과 겹치므로 아래 롤링 원점 검증을 함께 본다 |
| 롤링 원점 검증 (보조) | 원점 2018-08 · 2019-08 · 2020-08, 각 24개월 예측 평균 | 한 구간(코로나 시기) 결과에 모형 선택이 좌우되는 것을 막는다. 모든 예측이 2022-08 이전에 끝나 테스트와 겹치지 않음 |
| 테스트 | 2022-09 ~ 2024-08 (24개월) | 마지막 2년. 겨울·여름 정점이 각각 두 번 들어가고 방역 해제 후 회복기 예측력을 본다. **한 번만 평가** |
| 보조 테스트 | 원점 2022-08 · 2023-02 · 2023-08 · 2024-02, 남은 24·18·12·6개월 | 테스트 원점이 하나뿐인 한계를 보완한다. 채택 사양을 고정한 채 원점마다 재적합하며 재선정하지 않는다. 평가 구간이 겹쳐 본 테스트를 대체하지 않는다 (`08_test_rolling.csv`) |
| 예측 방식 | 원점에서 24개월 앞까지 한 번에 (중간 실제값 미사용) | 기획 목표 그대로 평가. 1~12개월과 13~24개월 오차를 나눠서도 본다 |
| 비교 기준 | 원점 직전 12개월 값을 2년 반복 (계절 나이브) | 원점까지의 정보만 쓰는 가장 단순한 계절 예측. `shift(12)` 는 13~24개월째에 예측 구간 실제값을 쓰게 되어 쓰지 않는다 |
| 지표 | MAE, RMSE, WAPE(%), **MASE** (분모 = 각 예측 원점의 적합 자료에서 구한 12개월 시차 평균 절대차) | 질환 간 규모 차이가 커서 MASE 로 비교 |
| 모델 척도 | log1p (평가는 원 척도) | 유행기 진폭이 수준에 비례하는 곱셈형 계절성 |
| 외생변수 | 분기 더미 Q2~Q4 (또는 연간 푸리에, 7-1 에서 검증으로 선택), 진료일수, 방역기간 더미 | 실현된 공휴일·방역 일정을 사용하면 사후 조건부 예측으로 구분한다. 계절 차분(D=1) 모형에는 계절 항을 넣지 않는다 (`exog_cols`) |
| 방역기간 더미 | 2020-02-23 ~ 2022-04-17 중 그 달 일수의 절반 이상이면 1 (2020-03 ~ 2022-04) | 정책 이력이다. 종료 전 원점에서 실제 종료일은 미래 정보다. |
| 방역 가정 | 예측 구간의 방역 더미는 원점 시점 상태 유지 (`nt.COVID_POLICY = "hold"`, `nt.policy_exog`) | 질환별 최종본과 10번이 같은 규칙. 학습·재적합에는 실제값. `"actual"` 은 사후 민감도 비교용, 방역 제외는 `USE_COVID_DUMMY = False` |
| 정상성 검증 | **모든 후보**가 학습 구간에서 ① 외생 효과를 뺀 뒤 후보의 차분을 적용한 계열이 ADF(p<0.05)·KPSS(p≥0.05) 모두 정상, ② AR 특성근이 모두 단위원 밖. 통과한 후보만 최종 선택 | `disease_review.reason`·`nd.diagnostics`(질환별 최종본), `mv.multivariate_diagnostics`(10번). SES·HWES 는 비정상 상태공간 모형이라 해당 없음. Ljung–Box 는 표시용 |

일별 함수(`make_exog`, `seasonal_naive`, `DAILY_*` 상수)는 EDA 와 다변량 노트북용으로 남아 있다.

**금지:** `*_phase_eda` 4개 열은 테스트 기간을 포함한 전체 관측값으로 만든 변수라 **EDA 에서만** 쓴다.
`make_exog`·`make_exog_monthly` 는 이 열들을 넣지 않으며, 넣으면 assert 로 멈춘다.

## 다변량·지수평활 노트북 (`10_var_varmax_es.ipynb`)

네 질환을 한꺼번에 다루는 VAR 계열(VAR, VARX, VARMA, VARMAX)과 지수평활(SES, HWES)을 **팀 공통 월별 기준**으로 평가한다.
월 합계, 학습 2014-01~2020-08(80개월) / 검증 2020-09~2022-08(24개월) / 테스트 2022-09~2024-08(24개월), 원점에서 24개월을 한 번에 예측,
기준 = 전년 같은 달 반복, 주 지표 MASE(m=12). 보조로 롤링 원점(2018-08·2019-08·2020-08) 검증을 함께 본다.
[10번 통합 노트북](notebooks/10_var_varmax_es.ipynb) 하나만 전체 실행한다. 기본 결과 위치는 `results/multivariate/`이며 이전 파일이 있으면 `results/mv_runs/<UTC 실행시각>/multivariate/`에 저장한다. 취합 시 노트북 마지막에 표시된 경로의 summary.csv 한 건을 사용한다.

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

## 통합 VAR 결과 해석

- 방역 정책은 각 원점 상태를 유지한다. 전환 전 상수 열은 삭제하고, 실제 진료일수에 조건부로 예측한다. 13_policy_sensitivity.csv의 actual은 사후 비교, omit은 방역·감쇠를 제외한 재적합이다. best는 가정별 단순 최저 오차, 최종선정은 적격 기준을 반영한 결과다.
- 1차 차분 VARX는 진료일수·방역·계절 항도 차분한다. K0은 분기, K1~4는 연간 푸리에 쌍 수다. 감쇠는 첫 방역 전환의 반감기를 3개월로 가정한다. 혼합 차분은 감기·눈병·천식에 계절 및 일반 차분을, 피부염에 계절 차분만 적용한다.
- 원점마다 BIC를 다시 선택하고 104개월 재적합에도 같은 규칙을 적용한다. 10_input_tests.csv는 입력 검정, 10_candidates.csv는 원점별 안정성·잔차·오류, 13_selected.csv는 후보 전체와 선정 여부를 기록한다. 적격 조건은 80·104개월 진단과 세 원점 예측 완결성이다. 56·68개월 진단은 보조로 보고한다. 검증 평균 MASE가 최소인 후보를 선택하며 동률이면 롤링 평균을 쓴다. 지수평활에는 정상성 기준을 적용하지 않는다.
- 검증과 테스트의 MASE 분모는 각각 80·104개월 이력의 전년 동월 절대차 평균이다. 연차별 분모도 104개월을 쓴다. 15_mase_scales.csv, 15_refit.csv, 15_predictions.csv와 report.md를 함께 확인한다. 95% 구간은 달력·모수 고정 조건이며 VAR은 역차분 후 공분산을 누적한다. 계절차분 VARMA는 첫 12개월만 구간을 제공한다.
- 7-3의 K0~3 수준 대조군과 8장의 선정 모형은 구분한다. FEVD는 12개월 시계의 24가지 변수 순서다. 자기상관이 남으면 충격반응과 선행 관계는 탐색적 결과다. 적격 VAR·VARX가 없으면 8장을 건너뛰고 나머지 평가를 계속한다.
- 기존 평가 기간을 이미 확인했고 차분·푸리에 후보도 앞 104개월에서 탐색했다. 검증창은 겹치며 독립적인 성능 확인에는 새 기간이 필요하다. 합성 자료 검사는 `python -m pytest -q tests/test_nhis_mv.py tests/test_var_review.py tests/test_mv_pipeline.py`로 실행한다.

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
│   ├── disease_review/              # 질환별 실행본: 감기·천식·눈병·피부염담당.ipynb, run.py(일괄 실행·점검·검산), README.md
│   ├── 10_var_varmax_es.ipynb       # 4개 질환 동시 분석: VAR·VARMA·VARMAX·SES·HWES (심화 검토 포함)
│   ├── 12_multivariate_comparison.ipynb  # 4변량 ARX·VARX 비교, 사양 탐색, 계수 축소
│   ├── 13_cold_eye.ipynb            # 감기·눈병 희소 VARX
│   └── 14_cold_asthma.ipynb         # 감기·천식 베이지안 VARX
├── src/
│   ├── disease_stages.py            # 질환별 실행본 공통 10단계 (Analysis: 로딩→EDA→…→요약 저장)
│   ├── disease_review.py            # 담당별 후보(specs)·원점 검증·진단 판정·최적화 안정성·채점·보조 테스트·12번 대조
│   ├── eye_backtest.py              # 눈병 중첩 검증 (외부 원점 56·68·80, 내부 창 1·3·5개)
│   ├── nhis_ts.py                   # 공통 상수·함수 (검증, 월별 집계, 분할, 외생변수, 지표, 검정, 글꼴)
│   ├── nhis_disease.py, nhis_eye.py # SARIMAX 적합·진단·예측, 방역 개입(초기 감쇠) 설계
│   ├── nhis_mv.py                   # 다변량·지수평활 (VAR/VARX, VARMA/VARMAX, SES/HWES, 진단)
│   ├── mv_pipeline.py, var_review.py  # 10번: 원점별 후보 검정·선정, 심화 검정
│   ├── mv_comparison.py, mv_search.py, mv_shrink.py  # 12번: 비교, 사양 탐색, 계수 축소
│   ├── mv_pairs.py, mv_pair_mc.py, pair_audit.py      # 13·14번: 2변량 적합, 모의 검정, 검산
│   ├── rolling_audit.py, audit_evidence.py            # 중첩 시계열 검증, 팀원 결과 검산
│   └── synthetic.py                 # 테스트용 합성 데이터 (실제 테이블과 같은 24열)
├── scripts/
│   ├── run_cells.py                 # 노트북 코드 셀을 별도 프로세스에서 순차 실행 (audit_project 가 사용)
│   ├── audit_project.py             # 10·12·13·14번과 팀원 노트북 일괄 검증 (docs/team_audit.md)
│   ├── run_sample.py                # 합성 샘플로 다변량 흐름 전체 실행·검산 (make sample)
│   └── make_synthetic_data.py       # 합성 데이터 CSV 생성
├── tests/                           # pytest (단위·경계 입력, 실행기 스모크) + sample_monthly.csv(합성)
├── docs/                            # report_template, team_audit, bivariate, mv_search, mv_shrink, eye_methods
├── results/                         # 실행 시 자동 생성 (저장소에는 올리지 않음)
├── requirements.txt                 # 최소 버전 / requirements-lock.txt: 검증한 정확한 버전
├── Dockerfile, Makefile, pyproject.toml, .github/workflows/tests.yml
└── SECURITY.md                      # 공개 저장소 보안 규칙
```

| 질환 | 대상 열 | EDA 전용 구간 열 |
|---|---|---|
| 감기 | `감기진료건수` | `cold_phase_eda` |
| 눈병 | `눈병진료건수` | `eye_phase_eda` |
| 천식 | `천식진료건수` | `asthma_phase_eda` |
| 피부염 | `피부염진료건수` | `dermatitis_phase_eda` |

## 재현과 테스트

```bash
pip install -r requirements.txt          # 또는 정확한 버전: requirements-lock.txt
make test                                 # 빠른 단위 테스트 (python -m pytest -q -m "not slow")
make test-all                             # 합성 데이터로 질병담당 실행기·10번 노트북 전체 실행까지
make lint                                 # 문법·미사용 이름 검사 (ruff, pyflakes 규칙)
docker build -t nhis-ts . && docker run --rm nhis-ts   # 컨테이너에서 전체 테스트
```

- 테스트는 실제 데이터 없이 `src/synthetic.py` 의 합성 데이터(같은 24열 구조)로 돈다.
- 검증 범위: 날짜 자료형, 결측·음수·중복·누락 거부, 분할 겹침, 누수 변수 차단, 지표 계산값, 예측 날짜·구간, 잔차 검정, 최적화 안정성, 보조 테스트 원점, 채택 보류 분기, 저장 결과 검산, 스크립트 입력 오류.
- GitHub Actions 가 push 마다 린트(ruff)와, Python 3.10 + pandas 2.2(서버와 같은 계열)·Python 3.13 + 고정 버전 두 환경의 pytest 를 실행한다.
- 모형 적합은 난수를 쓰지 않는다. 다만 우도가 평평한 사양은 BLAS·패키지 버전에 따라 최적점이 달라질 수 있어, L-BFGS 해를 Powell로 다시 구해 로그우도 차이가 0.05를 넘으면 실패로 처리한다. 이 검사 뒤에는 서버·Python 3.10·3.13 환경의 채택 판정이 같다.

## 주의

- 진료건수는 진료 '건수'이므로 환자 수나 발생률로 해석하지 않는다.
- 2024년은 8월까지이므로 연도 비교는 1~8월로 맞춘다.
- 서버 접속 정보(`~/.dbenv`, 비밀번호, 키)와 데이터 CSV 는 이 공개 저장소에 올리지 않는다. 자세한 규칙은 [SECURITY.md](SECURITY.md).
