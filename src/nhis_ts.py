"""5차 팀프로젝트 공통 시계열 분석 모듈 (NHIS 전국 진료건수).

네 명의 질환 담당자가 같은 분할, 같은 지표, 같은 비교 기준으로 결과를 내도록
공통 상수와 함수를 한곳에 모았다. 노트북에서는 DISEASE 값만 바꿔서 쓴다.

팀 기준 (2026-12-17 확정): 원자료는 일별이지만 분석 단위는 **월별 합계**이고,
원점에서 **24개월 앞**을 한 번에 예측한다. 검증·테스트는 각각 24개월이다.
일별 함수(make_exog, seasonal_naive 의 lag 기본값, DAILY_* 상수)는 EDA 와 다변량 모듈용으로 남겨 둔다.

주의: *_phase_eda 열은 전체 기간(테스트 포함)으로 만든 변수라 EDA 전용이다.
      예측 모델의 입력(exog)에 넣으면 데이터 누수가 생긴다.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. 공통 상수 (팀 합의 대상: 바꾸면 네 명 모두 같이 바꾼다)
# ---------------------------------------------------------------------------
NHIS_MODULE = "/usr/local/share/p3/nhis.py"   # 공용 서버 조회 모듈
EXPECTED_SHAPE = (3896, 24)
START, END = "2014-01-01", "2024-08-31"

DISEASES = {
    "감기":   {"col": "감기진료건수",   "phase": "cold_phase_eda",       "slug": "cold"},
    "눈병":   {"col": "눈병진료건수",   "phase": "eye_phase_eda",        "slug": "eye"},
    "천식":   {"col": "천식진료건수",   "phase": "asthma_phase_eda",     "slug": "asthma"},
    "피부염": {"col": "피부염진료건수", "phase": "dermatitis_phase_eda", "slug": "dermatitis"},
}
TARGET_COLS = [v["col"] for v in DISEASES.values()]
PHASE_COLS = [v["phase"] for v in DISEASES.values()]

# 팀 분할 (12/17 확정): 테스트 = 마지막 24개월, 검증 = 그 앞 24개월, 학습 = 그 이전 80개월.
# 날짜 경계라 월별(MS)·일별 인덱스 모두에 그대로 쓸 수 있다.
SPLIT = {
    "train": ("2014-01-01", "2020-08-31"),
    "valid": ("2020-09-01", "2022-08-31"),
    "test":  ("2022-09-01", "2024-08-31"),
}
FREQ = "MS"        # 월 시작일 인덱스
SEASON = 12        # 연간 계절 주기 (개월)
HORIZON = 24       # 원점에서 24개월 앞까지 한 번에 예측
STEP = 24          # 원점 이동 간격 = HORIZON → 평가 구간 24개월을 한 번에 예측 (중간 실제값 미사용)
N_MONTHS = 128     # 2014-01 ~ 2024-08
# 롤링 원점 교차검증 원점 (검증 영역 2022-08 까지 안에서 24개월씩 예측). 마지막 원점 = 고정 검증 구간
CV_ORIGINS = ("2018-08-31", "2019-08-31", "2020-08-31")
STATIONARY_ALPHA = 0.05   # 후보별 정상성 판정 유의수준 (ADF p < α, KPSS p ≥ α)
COVID_POLICY = "hold"      # 예측 구간 방역 가정: 원점 시점 상태 유지 (12/18 팀 확정). "actual" 은 사후 민감도 분석용
CLINIC_DAYS_CENTER = 25.0   # 진료일수(월~토 비공휴일) 중심화 값 (12/18 팀 확정)
MONTHLY_FOURIER_K = 0   # 월별 기본은 분기 더미로 계절성 표현. 푸리에를 쓰려면 1~6

# 일별 기준 (EDA·다변량 모듈용)
DAILY_SEASON = 7
DAILY_HORIZON = 7
DAILY_STEP = 7
FOURIER_K = 3      # 일별 make_exog 의 연간 푸리에 항 개수 (sin/cos 각 K개)
YEAR = 365.25

# 코로나19 방역 기간 더미: 데이터로 추정한 phase_eda 와 달리 정책 일자로 미리 정한 값이라
# 미래 관측을 쓰지 않는다. (위기경보 '심각' 2020-02-23 ~ 사회적 거리두기 해제 2022-04-18)
COVID_PERIOD = ("2020-02-23", "2022-04-17")

DATE_COL = "날짜"


REQUIRED_PACKAGES = {
    "pandas": "2.0", "numpy": "1.24", "matplotlib": "3.7",
    "seaborn": "0.12", "scipy": "1.10", "statsmodels": "0.14",
}


def check_environment(strict: bool = True) -> pd.DataFrame:
    """필수 라이브러리 설치 여부와 최소 버전을 확인한 표를 돌려준다.

    공용 Jupyter 커널은 외부망이 막혀 pip 설치가 안 되므로, 부족하면 팀장에게 설치를 요청한다.
    strict=True 이면 문제가 있을 때 ImportError 를 낸다.
    """
    import importlib

    rows = []
    for name, minimum in REQUIRED_PACKAGES.items():
        try:
            ver = importlib.import_module(name).__version__
            ok = _version_tuple(ver) >= _version_tuple(minimum)
        except ImportError:
            ver, ok = "없음", False
        rows.append({"패키지": name, "설치 버전": ver, "최소 버전": minimum, "통과": ok})
    table = pd.DataFrame(rows).set_index("패키지")
    if strict and not table["통과"].all():
        bad = table.index[~table["통과"]].tolist()
        raise ImportError(f"라이브러리 없음 또는 버전 부족: {bad} → 팀장에게 서버 설치 요청")
    return table


def _version_tuple(v: str) -> tuple:
    out = []
    import re

    for part in v.split(".")[:3]:
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    return tuple(out)


# ---------------------------------------------------------------------------
# 2. 로딩과 검증
# ---------------------------------------------------------------------------
def load_csv(path: str) -> pd.DataFrame:
    """서버 밖(로컬, Colab)에서 NHIS_national_ready.csv 를 읽을 때 사용."""
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=[DATE_COL])


def validate(df: pd.DataFrame) -> None:
    """공용 데이터가 기대한 모양인지 확인. 문제가 있으면 ValueError."""
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"데이터 크기 {df.shape} != {EXPECTED_SHAPE}")
    missing = [c for c in [DATE_COL, *TARGET_COLS, *PHASE_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"필수 열 없음: {missing}")
    d = _normalize_dates(df[DATE_COL])
    if d.isna().any():
        raise ValueError(f"날짜로 바꿀 수 없는 값 {int(d.isna().sum())}개")
    if d.duplicated().any():
        dup = d[d.duplicated()].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"날짜 중복 {len(dup)}개: {dup[:5]}")
    full = pd.date_range(START, END, freq="D")
    got = pd.DatetimeIndex(d)
    missing, extra = full.difference(got), got.difference(full)
    if len(missing) or len(extra):
        raise ValueError(
            f"날짜 누락 또는 범위 오류: 범위 {got.min().date()} ~ {got.max().date()} ({len(got)}행), "
            f"누락 {len(missing)}개 {[x.date().isoformat() for x in missing[:5]]}, "
            f"범위 밖 {len(extra)}개 {[x.date().isoformat() for x in extra[:5]]}")
    if df.isna().any().any():
        raise ValueError("결측치 존재")
    if (df[TARGET_COLS] < 0).any().any():
        raise ValueError("음수 진료건수 존재")


def _normalize_dates(values) -> pd.Series:
    """문자열·date·datetime64[s/ms/us/ns]·타임존 유무와 관계없이 tz 없는 datetime64[ns] 자정으로 통일.

    pandas 2 이상에서 MySQL 조회 결과가 datetime64[s] 로 오면 date_range(ns) 와 dtype 이 달라
    Series.equals 가 False 가 되는 문제가 있어 비교 전에 반드시 이 함수를 거친다.
    """
    d = pd.to_datetime(pd.Series(values).reset_index(drop=True), errors="coerce")
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    return d.astype("datetime64[ns]").dt.normalize()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """검증 후 날짜 인덱스(일 단위 freq)로 바꾼 복사본을 돌려준다."""
    validate(df)
    out = df.copy()
    out[DATE_COL] = _normalize_dates(out[DATE_COL]).values
    out = out.set_index(DATE_COL).sort_index().asfreq("D")
    return out


def disease_info(name: str) -> dict:
    if name not in DISEASES:
        raise ValueError(f"DISEASE 는 {list(DISEASES)} 중 하나여야 합니다: {name!r}")
    return DISEASES[name]


# ---------------------------------------------------------------------------
# 3. 분할과 외생변수
# ---------------------------------------------------------------------------
def split(obj):
    """Series/DataFrame 을 SPLIT 기준 (train, valid, test) 로 나눈다."""
    parts = tuple(obj.loc[a:b] for a, b in SPLIT.values())
    n = sum(len(p) for p in parts)
    if n != len(obj.loc[SPLIT["train"][0]:SPLIT["test"][1]]):
        raise ValueError("분할 구간이 겹치거나 비어 있음")
    return parts


def make_exog(df_ts: pd.DataFrame, use_covid: bool = True, fourier_k: int = FOURIER_K) -> pd.DataFrame:
    """SARIMAX 외생변수. 모두 예측 시점에 미리 알 수 있는 값만 사용한다.

    - hol_weekday : 평일 공휴일 (주말 공휴일은 주간 계절성이 이미 반영)
    - hol_weekend : 주말과 겹친 공휴일
    - before/after: 공휴일 직전·직후 비공휴일
    - fourier     : 연간 계절성 sin/cos
    - covid       : 정책 일자 기준 방역 기간 더미 (선택)
    """
    idx = df_ts.index
    X = pd.DataFrame(index=idx)
    hol = df_ts["is_holiday"].astype(int)
    wkend = df_ts["is_weekend"].astype(int)
    X["hol_weekday"] = hol * (1 - wkend)
    X["hol_weekend"] = hol * wkend
    X["before_holiday"] = df_ts["is_before_holiday"].astype(int)
    X["after_holiday"] = df_ts["is_after_holiday"].astype(int)
    t = (idx - pd.Timestamp(START)).days.values
    for k in range(1, fourier_k + 1):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * t / YEAR)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * t / YEAR)
    if use_covid:
        a, b = COVID_PERIOD
        X["covid"] = ((idx >= a) & (idx <= b)).astype(int)
    leak = [c for c in X.columns if c.endswith("_phase_eda")]
    assert not leak, f"누수 변수 포함: {leak}"
    return X.astype(float)


def to_monthly(df_ts: pd.DataFrame) -> pd.DataFrame:
    """일별 자료(prepare 결과)를 월별로 집계한다. 인덱스는 월 시작일(freq=MS).

    열: 4질환 진료건수 월 합계, n_days(달력 일수), n_clinic_days(진료일수: 월~토 중 공휴일 아닌 날),
        n_workdays(월~금 중 공휴일 아닌 날, EDA 참고용), n_holiday_weekday(평일 공휴일),
        covid_days(방역기간에 든 날 수).
    실제 일정을 집계한다. 원점 이후 미확정 정책과 임시공휴일은 별도 가정이 필요하다. 불완전한 달이 있으면 ValueError.
    시간 복잡도 O(n), 공간 O(n/30).
    """
    need = [*TARGET_COLS, "is_holiday", "is_weekend"]
    miss = [c for c in need if c not in df_ts.columns]
    if miss:
        raise ValueError(f"월별 집계에 필요한 열 없음: {miss}")
    idx = df_ts.index
    hol, wkend = df_ts["is_holiday"].astype(int), df_ts["is_weekend"].astype(int)
    a, b = COVID_PERIOD
    daily = pd.DataFrame({
        **{c: df_ts[c].astype(float) for c in TARGET_COLS},
        "n_days": 1,
        "n_clinic_days": ((hol == 0) & (idx.day_of_week != 6)).astype(int),   # 일요일·공휴일 제외, 토요일 포함
        "n_workdays": ((hol == 0) & (wkend == 0)).astype(int),
        "n_holiday_weekday": ((hol == 1) & (wkend == 0)).astype(int),
        "covid_days": ((idx >= a) & (idx <= b)).astype(int),
    }, index=idx)
    m = daily.resample(FREQ).sum()
    full_days = m.index.days_in_month
    if (m["n_days"].values != full_days).any():
        bad = m.index[m["n_days"].values != full_days].strftime("%Y-%m").tolist()
        raise ValueError(f"일수가 모자란 달: {bad}")
    return m.asfreq(FREQ)


def make_exog_monthly(dfm: pd.DataFrame, use_covid: bool = True, use_quarter: bool = True,
                      use_workdays: bool = True, fourier_k: int = MONTHLY_FOURIER_K) -> pd.DataFrame:
    """월별 SARIMAX·음이항 외생변수. 원점 이후 실제 정책 일정을 쓰면 사후 조건부 예측이다.

    - Q2·Q3·Q4   : 분기 더미 (1분기 기준). fourier_k ≥ 1 이면 대신 연간 푸리에 sin/cos 를 쓴다
    - workdays   : 그 달의 진료일수(월~토 중 공휴일 아닌 날, n_clinic_days) − 25
                   (월평균 약 25일로 중심화, 계수 = 진료일 하루당 효과)
    - covid      : 그 달 일수의 절반 이상이 방역기간(2020-02-23~2022-04-17)이면 1
    계절 차분(D=1, s=12)을 쓰는 모형에는 분기 더미·푸리에를 넣지 않는다 (차분하면 사라짐).
    """
    miss = [c for c in ["n_days", "n_clinic_days", "covid_days"] if c not in dfm.columns]
    if miss:
        raise ValueError(f"to_monthly() 결과가 아님: {miss} 열 없음")
    idx = dfm.index
    X = pd.DataFrame(index=idx)
    if fourier_k:
        t = (idx.year - idx[0].year) * 12 + idx.month - 1
        for k in range(1, fourier_k + 1):
            X[f"sin{k}"] = np.sin(2 * np.pi * k * t / 12)
            X[f"cos{k}"] = np.cos(2 * np.pi * k * t / 12)
    elif use_quarter:
        for q in (2, 3, 4):
            X[f"Q{q}"] = (idx.quarter == q).astype(int)
    if use_workdays:
        X["workdays"] = dfm["n_clinic_days"].astype(float) - CLINIC_DAYS_CENTER
    if use_covid:
        X["covid"] = (dfm["covid_days"] / dfm["n_days"] >= 0.5).astype(int)
    leak = [c for c in X.columns if c.endswith("_phase_eda")]
    assert not leak, f"누수 변수 포함: {leak}"
    return X.astype(float)


def policy_exog(x: pd.DataFrame | None, origin, policy: str = COVID_POLICY) -> pd.DataFrame | None:
    """원점 이후의 방역 더미만 가정에 맞게 바꾼다. 원점까지의 값은 그대로 둔다.

    - hold   : 원점 시점의 방역 상태를 예측 구간 내내 유지 (원점에서 알 수 있는 정보만 사용, 기본)
    - actual : 실제 방역 일정 (종료일은 원점에서 미래 정보 → 사후 조건부 비교용)
    - omit   : 방역 열 자체를 뺀다 (학습 구간에서도 빠짐)
    """
    if policy not in ("hold", "actual", "omit"):
        raise ValueError(f"알 수 없는 방역 가정: {policy!r} (hold/actual/omit)")
    if x is None or "covid" not in x:
        return x
    if policy == "omit":
        return x.drop(columns="covid")
    out = x.copy()
    if policy == "hold":
        out.loc[out.index > origin, "covid"] = x.loc[origin, "covid"]
    return out


def rolling_origin_cv(y: pd.Series, candidates, dfm: pd.DataFrame | None = None,
                      origins=CV_ORIGINS, horizon: int = HORIZON, use_log: bool = True,
                      exog_kwargs: dict | None = None, m: int = SEASON,
                      policy: str = COVID_POLICY) -> tuple[pd.DataFrame, pd.DataFrame]:
    """확장 창 롤링 원점 교차검증. 원점마다 그 이전 자료로 적합하고 다음 horizon 개월을 예측한다.

    고정 검증 구간(2020-09~2022-08)이 방역기간과 겹쳐 결과가 그 시기에 좌우되는 문제를 보완한다.
    마지막 예측 시점이 테스트 시작(2022-09) 이전이어야 하며, 아니면 ValueError.
    기준(계절 나이브)도 같은 원점에서 함께 평가한다. 예측 구간 방역 더미는 policy 가정(기본 hold)을 따른다.
    반환: (원점별 표, 후보별 평균 표 — MASE 오름차순)
    시간 복잡도: 원점 R × 후보 K × SARIMAX 적합.
    """
    test_start = pd.Timestamp(SPLIT["test"][0])
    rows = []
    X_all = make_exog_monthly(dfm, **(exog_kwargs or {})) if dfm is not None else None
    for o in origins:
        o = pd.Timestamp(o)
        tr = y.loc[:o]
        ev = y.loc[o + pd.offsets.Day(1):].iloc[:horizon]
        if len(ev) < horizon or ev.index[-1] >= test_start:
            raise ValueError(f"원점 {o.date()}: 예측 구간이 테스트와 겹치거나 {horizon}개월이 안 됨")
        base = seasonal_naive_origin(y, ev.index, m)
        rows.append({"원점": o.date(), "모형": "기준: 전년 같은 달", **metrics(ev, base, tr, m)})
        Xp = policy_exog(X_all, tr.index[-1], policy)
        Xtr = Xp.loc[tr.index] if Xp is not None else None
        Xev = Xp.loc[ev.index] if Xp is not None else None
        if Xtr is not None:      # 학습 구간에서 변화가 없는 열(예: 2019년 원점의 covid)은 추정 불가 → 제외
            keep = Xtr.columns[Xtr.nunique() > 1]
            Xtr, Xev = Xtr[keep], Xev[keep]
        tab, _ = compare_candidates(to_model_scale(tr, use_log), to_model_scale(ev, use_log), tr, ev,
                                    candidates, Xtr, Xev, use_log, m)
        for name, r in tab.iterrows():
            rows.append({"원점": o.date(), "모형": name, **r.to_dict()})
    per = pd.DataFrame(rows)
    num = [c for c in ["MAE", "RMSE", "WAPE(%)", "MASE"] if c in per]
    mean = per.groupby("모형")[num].mean().sort_values("MASE")
    mean["원점 수"] = per.groupby("모형")["MASE"].count()
    return per, mean


# ---------------------------------------------------------------------------
# 4. 변환
# ---------------------------------------------------------------------------
def to_model_scale(y: pd.Series, use_log: bool) -> pd.Series:
    return np.log1p(y) if use_log else y.astype(float)


def from_model_scale(z, use_log: bool):
    return np.expm1(z) if use_log else z


# ---------------------------------------------------------------------------
# 5. 지표와 비교 기준
# ---------------------------------------------------------------------------
def metrics(y_true: pd.Series, y_pred: pd.Series, y_train: pd.Series, m: int = SEASON) -> dict:
    """MAE, RMSE, WAPE(%), MASE.

    MASE 분모는 학습 구간에서 계절 나이브(m 기간 전 값, 월별 기본 12) 의 평균 절대오차다.
    질환마다 규모가 달라도 비교 가능하며, 1보다 작으면 학습 구간 '전년 같은 달' 오차보다 작다는 뜻.
    MAPE 는 값이 매우 작은 시점에 폭주하므로 WAPE 를 주로 쓴다 (월 합계에서는 MAPE 도 보조로 가능).
    """
    y_true, y_pred = y_true.align(y_pred, join="inner")
    if len(y_true) == 0:
        raise ValueError("실제값과 예측값의 날짜가 겹치지 않음")
    err = (y_true - y_pred).astype(float)
    scale = np.mean(np.abs(y_train.values[m:] - y_train.values[:-m]).astype(float))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("MASE 분모가 0 이거나 계산 불가 (학습 구간이 너무 짧거나 값이 일정함)")
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE(%)": float(np.sum(np.abs(err)) / np.sum(np.abs(y_true)) * 100),
        "MASE": float(np.mean(np.abs(err)) / scale),
        "n": int(len(err)),
    }


def seasonal_naive(y_full: pd.Series, index: pd.DatetimeIndex, lag: int = DAILY_SEASON) -> pd.Series:
    """일별 비교 기준: lag 일 전 값 (기본 전주 같은 요일). 예측 기간 ≤ lag 인 롤링 예측용."""
    pred = y_full.shift(lag).reindex(index)
    if pred.isna().any():
        raise ValueError("기준 예측에 필요한 과거 값이 부족함")
    return pred.rename("seasonal_naive")


def seasonal_naive_origin(y_full: pd.Series, index: pd.DatetimeIndex, m: int = SEASON) -> pd.Series:
    """월별 비교 기준: 원점(index 첫 시점 직전) 이전 마지막 m 개월 값을 예측 기간 동안 반복.

    24개월 예측에서 단순 shift(12) 를 쓰면 13~24개월째에 예측 구간 안의 실제값을 쓰게 되므로
    원점까지의 정보만 쓰도록 마지막 한 해를 그대로 이어 붙인다.
    """
    hist = y_full.loc[y_full.index < index[0]]
    if len(hist) < m:
        raise ValueError(f"기준 예측에 필요한 과거 {m}개 값이 부족함 ({len(hist)}개)")
    last = hist.iloc[-m:].values
    return pd.Series(np.resize(last, len(index)), index=index, name="seasonal_naive")


# ---------------------------------------------------------------------------
# 6. 정상성 검정
# ---------------------------------------------------------------------------
def stationarity_table(z: pd.Series, m: int = SEASON) -> pd.DataFrame:
    """원본·1차 차분·계절 차분·복합 차분에 ADF 와 KPSS 를 적용한 표.

    ADF 귀무가설: 단위근 있음(비정상) → p<0.05 면 정상
    KPSS 귀무가설: 정상 → p<0.05 면 비정상
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    variants = {
        "원본": z,
        "1차 차분 d=1": z.diff(),
        f"계절 차분 D=1(s={m})": z.diff(m),
        f"복합 d=1,D=1": z.diff(m).diff(),
    }
    rows = []
    for name, s in variants.items():
        s = s.dropna()
        adf = adfuller(s, autolag="AIC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS p값 범위 밖 경고
            kp = kpss(s, regression="c", nlags="auto")
        rows.append({
            "변환": name, "n": len(s), "표준편차": s.std(),
            "ADF 통계량": adf[0], "ADF p": adf[1], "ADF 시차": adf[2],
            "KPSS 통계량": kp[0], "KPSS p": kp[1],
            "판정": _judge(adf[1], kp[1]),
        })
    return pd.DataFrame(rows).set_index("변환")


def _judge(p_adf: float, p_kpss: float) -> str:
    a, k = p_adf < 0.05, p_kpss >= 0.05
    if a and k:
        return "정상 (두 검정 일치)"
    if not a and not k:
        return "비정상 (두 검정 일치)"
    return "추세정상/판정 엇갈림" if not a else "차분정상 의심/판정 엇갈림"


# ---------------------------------------------------------------------------
# 7. 모델 적합과 롤링 예측
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    order: tuple
    seasonal_order: tuple = (0, 0, 0, 0)
    use_exog: bool = False
    trend: str | None = None          # 차분이 없는 모형(d=0, D=0)은 "c" 로 절편을 넣는다
    exog_cols: tuple | None = None    # 외생변수 일부만 쓸 때 열 이름 (None 이면 전부)


def exog_for(cand: Candidate, X: pd.DataFrame | None) -> pd.DataFrame | None:
    """후보가 쓰는 외생변수 열만 골라 돌려준다. use_exog=False 면 None.

    exog_cols 중 X 에 없는 열은 건너뛴다 (예: 롤링 원점 검증에서 학습 구간에 변화가 없어 뺀 covid).
    예) 계절 차분(D=1) 모형은 분기 더미를 빼고 exog_cols=("workdays", "covid") 만 쓴다.
    """
    if not cand.use_exog:
        return None
    if X is None:
        raise ValueError(f"{cand.name}: use_exog=True 인데 외생변수가 없음")
    if cand.exog_cols is None:
        return X
    cols = [c for c in cand.exog_cols if c in X.columns]
    if not cols:
        raise ValueError(f"{cand.name}: exog_cols {cand.exog_cols} 가 외생변수에 없음")
    return X[cols]


def fit_sarimax(z: pd.Series, cand: Candidate, exog: pd.DataFrame | None = None, maxiter: int = 200):
    """SARIMAX 적합. 수렴 여부를 함께 돌려준다."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(
        z, exog=exog_for(cand, exog),
        order=cand.order, seasonal_order=cand.seasonal_order, trend=cand.trend,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = model.fit(disp=False, maxiter=maxiter)
    converged = bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True
    if any("converge" in str(x.message).lower() for x in w):
        converged = False
    return res, converged


def rolling_forecast(res, z_eval: pd.Series, exog_eval: pd.DataFrame | None = None,
                     horizon: int = HORIZON, step: int = STEP, alpha: float | None = None):
    """학습한 파라미터를 고정한 채, step 기간마다 실제값을 붙이고 horizon 기간을 예측한다.

    월별 기본값(horizon = step = 24)에서는 평가 구간 24개월을 원점에서 한 번에 예측한다.

    매 원점에서 재추정하지 않으므로 빠르고, 평가 구간의 정보가 파라미터에 섞이지 않는다.
    시간 복잡도: 원점 수 R = n/step, 원점마다 O(step·k²) 필터 갱신 + O(horizon·k²) 예측
                 (k 는 상태공간 차원) → 전체 O(n·k²).
    alpha 를 주면 (예측값, 하한, 상한) DataFrame 을 돌려준다 (예: alpha=0.05 → 95% 구간).
    """
    preds = []
    cur = res
    use_exog = cur.model.exog is not None
    n = len(z_eval)
    for s in range(0, n, step):
        e = min(s + horizon, n)
        keep = min(step, e - s)
        x_f = exog_eval.iloc[s:e] if use_exog else None
        fc = cur.get_forecast(steps=e - s, exog=x_f)
        if alpha is None:
            part = pd.Series(np.asarray(fc.predicted_mean), index=z_eval.index[s:e])
        else:
            ci = np.asarray(fc.conf_int(alpha=alpha))
            part = pd.DataFrame({"pred": np.asarray(fc.predicted_mean),
                                 "lower": ci[:, 0], "upper": ci[:, 1]}, index=z_eval.index[s:e])
        preds.append(part.iloc[:keep])
        if s + step >= n:        # 마지막 원점: 더 예측할 것이 없으므로 실제값을 붙이지 않는다
            break                # (hold 가정의 상수 방역 열로 새 모형을 만들면 statsmodels 0.14 가 거부)
        x_o = exog_eval.iloc[s:s + keep] if use_exog else None
        cur = cur.extend(z_eval.iloc[s:s + keep], exog=x_o)
    out = pd.concat(preds)
    assert out.index.equals(z_eval.index), "예측 날짜와 평가 날짜 불일치"
    return out


def adf_kpss(s: pd.Series, regression: str = "c", alpha: float = STATIONARY_ALPHA) -> dict:
    """한 계열에 ADF·KPSS 를 함께 적용. 둘 다 정상을 지지할 때만 통과.

    regression="c" 는 상수 주위 정상, "ct" 는 선형 추세 주위 정상(추세 정상)을 검정한다.
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    s = pd.Series(s).dropna().astype(float)
    if len(s) < 20 or s.std() == 0:
        raise ValueError(f"정상성 검정에 쓸 값이 부족하거나 일정함 (n={len(s)})")
    p_adf = float(adfuller(s, autolag="AIC", regression=regression)[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # KPSS p값 표 범위 밖 경고
        p_kpss = float(kpss(s, regression=regression, nlags="auto")[1])
    return {"ADF p": p_adf, "KPSS p": p_kpss, "정상": bool(p_adf < alpha and p_kpss >= alpha),
            "판정": _judge(p_adf, p_kpss)}


def _arma_df(res) -> int:
    """Ljung–Box 자유도 차감용 ARMA 계수 수 (절편·외생·분산 제외)."""
    m = res.model
    return int(sum(getattr(m, k, 0) or 0 for k in
                   ("k_ar_params", "k_ma_params", "k_seasonal_ar_params", "k_seasonal_ma_params")))


def sarimax_diagnostics(res, cand: Candidate, z: pd.Series, X: pd.DataFrame | None = None,
                        lags=(12, 24), alpha: float = STATIONARY_ALPHA) -> dict:
    """SARIMA·SARIMAX·ARIMAX 후보 하나의 정상성 진단 (학습 구간).

    1) 입력 정상성: 외생 효과를 뺀 오차 u = z − Xβ̂ 에 후보의 차분(d, D·s)을 적용한 계열이
       ADF·KPSS 모두 정상인가. 후보가 ARMA 로 다루는 바로 그 계열이다.
       (β̂ 는 같은 적합에서 추정한 값이라 ADF 임계값이 약간 관대하다: 참고와 함께 본다)
       trend 에 't' 가 있으면 추세 정상('ct')으로 검정한다.
    2) AR 근: 계절 AR 을 포함한 AR 다항식 근의 최소 절댓값 > 1 (단위원 밖) 이면 정상.
       enforce_stationarity=False 로 적합하므로 따로 확인해야 한다. AR 항이 없으면 통과.
    3) 잔차 Ljung–Box(12·24): 남은 자기상관 표시용 (선택 기준 아님).
    정상성 통과 = 1) 과 2) 모두 만족. AR 항이 없으면 'AR 최소근' 은 NaN 이고 2) 는 자동 통과다.
    '입력 판정' 은 ADF·KPSS 결과를 글로 적은 것 (일치/엇갈림): 불통과 이유를 보고서에 적을 때 쓴다.
    """
    d, D, per = cand.order[1], cand.seasonal_order[1], cand.seasonal_order[3]
    u = z.astype(float).copy()
    Xc = exog_for(cand, X)
    if Xc is not None:
        beta = res.params[list(Xc.columns)]
        u = u - Xc.loc[u.index].astype(float) @ beta
    for _ in range(D):
        u = u.diff(per)
    for _ in range(d):
        u = u.diff()
    test = adf_kpss(u, "ct" if cand.trend and "t" in cand.trend else "c", alpha)
    roots = np.asarray(res.arroots) if len(np.atleast_1d(res.arroots)) else np.array([])
    min_root = float(np.abs(roots).min()) if roots.size else np.nan
    ar_ok = bool(np.isnan(min_root) or min_root > 1.0 + 1e-6)
    skip = d + D * per
    r = pd.Series(np.asarray(res.resid), index=z.index).iloc[max(skip, 1):]
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(r, lags=list(lags), model_df=_arma_df(res))["lb_pvalue"].values
    return {"입력 ADF p": test["ADF p"], "입력 KPSS p": test["KPSS p"], "입력 판정": test["판정"],
            "AR 항 수": int(roots.size), "AR 최소근": min_root,
            **{f"LB{l} p": float(v) for l, v in zip(lags, lb)},
            "정상성 통과": bool(test["정상"] and ar_ok)}


def negbin_diagnostics(res, lags=(12, 24), alpha: float = STATIONARY_ALPHA) -> dict:
    """음이항 회귀의 정상성 진단: 추세·외생 평균을 뺀 피어슨 잔차가 ADF·KPSS 모두 정상인가.

    잔차에 단위근이 남으면 평균식(추세 + X)이 비정상성을 설명하지 못한 것이다. AR 항은 없다.
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    r = pd.Series(np.asarray(res.resid_pearson))
    test = adf_kpss(r, "c", alpha)
    lb = acorr_ljungbox(r, lags=list(lags))["lb_pvalue"].values
    return {"입력 ADF p": test["ADF p"], "입력 KPSS p": test["KPSS p"], "입력 판정": test["판정"],
            "AR 항 수": 0, "AR 최소근": np.nan,
            **{f"LB{l} p": float(v) for l, v in zip(lags, lb)}, "정상성 통과": test["정상"]}


def pick_stationary(tab: pd.DataFrame, exclude=()) -> str:
    """정상성 통과 후보 중 검증 MASE 가 가장 낮은 모형 이름. 통과 후보가 없으면 ValueError."""
    t = tab.drop(index=[i for i in exclude if i in tab.index])
    if "정상성 통과" not in t:
        raise ValueError("정상성 진단 열이 없음 (compare_candidates 결과를 넘길 것)")
    ok = t[t["정상성 통과"].fillna(False).astype(bool) & t["MASE"].notna()]
    if ok.empty:
        raise ValueError("정상성을 통과한 후보가 없음: 차분(d·D)·추세(trend='ct')를 바꾼 후보를 추가할 것")
    return ok["MASE"].idxmin()


def compare_candidates(z_train, z_valid, y_train, y_valid, candidates, X_train=None, X_valid=None,
                       use_log=True, m: int = SEASON) -> tuple[pd.DataFrame, dict]:
    """후보 모형을 학습 구간에 적합하고 검증 구간 예측 지표로 비교 (월별: 원점에서 24개월 한 번에).

    후보마다 학습 구간 정상성 진단(sarimax_diagnostics: 차분·외생 제거 후 ADF·KPSS, AR 근, Ljung–Box)을
    함께 기록한다. 최종 선택은 pick_stationary 로 '정상성 통과' 후보 안에서 한다.
    """
    if not candidates:
        raise ValueError("후보 모형 목록이 비어 있음")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError("후보 모형 이름이 중복됨")
    if any(c.use_exog for c in candidates) and (X_train is None or X_valid is None):
        raise ValueError("use_exog=True 후보가 있는데 X_train/X_valid 가 없음")
    rows, fitted = [], {}
    for c in candidates:
        try:
            res, ok = fit_sarimax(z_train, c, X_train)
            zhat = rolling_forecast(res, z_valid, exog_for(c, X_valid))
            yhat = from_model_scale(zhat, use_log)
            met = metrics(y_valid, yhat, y_train, m)
            try:
                diag = sarimax_diagnostics(res, c, z_train, X_train)
            except ValueError as ex:
                diag = {"정상성 통과": False, "진단 오류": str(ex)[:80]}
            rows.append({"모형": c.name, "수렴": ok, "AIC": res.aic, "BIC": res.bic, **met, **diag})
            fitted[c.name] = res
        except Exception as ex:  # 한 후보 실패가 전체를 멈추지 않게
            rows.append({"모형": c.name, "수렴": False, "오류": str(ex)[:80]})
    table = pd.DataFrame(rows).set_index("모형")
    return table.sort_values("MASE") if "MASE" in table else table, fitted


# ---------------------------------------------------------------------------
# 7-1. 참고논문 기반 보강 (공통 가이드라인 2장)
#   - 예측 기간(h)별 지표: Jeon 2024 (PLOS ONE) 처럼 예측 기간별 성능을 따로 본다 (월별: 1~12·13~24개월)
#   - 음이항 회귀: Jang·Chun 2021 처럼 과산포 카운트를 직접 모델링한다
#   - 연간 푸리에 K 선택: Lee 2020 에서 질환별 계절 모양이 달라 K 를 검증으로 고른다
#   세 함수 모두 index 의 freq 와 무관하게 동작한다 (일별·주별·월별 공용).
# ---------------------------------------------------------------------------
def rolling_forecast_paths(res, z_eval: pd.Series, exog_eval: pd.DataFrame | None = None,
                           horizon: int = HORIZON, step: int = STEP) -> pd.DataFrame:
    """rolling_forecast 와 같은 원점에서 예측하되, 원점마다 horizon 개를 모두 남긴다.

    반환: 열 [origin, h, pred] (index = 예측 대상 날짜). h=1 은 원점 다음 날(기간).
    평가 구간 끝을 넘는 예측은 만들지 않으므로 마지막 원점은 h 가 짧을 수 있다.
    시간 복잡도는 rolling_forecast 와 같다 O(n·k²), 공간 O(n·horizon/step).
    """
    if horizon < 1 or step < 1:
        raise ValueError("horizon, step 은 1 이상이어야 함")
    use_exog = res.model.exog is not None
    if use_exog and exog_eval is None:
        raise ValueError("외생변수로 적합한 모형인데 exog_eval 이 없음")
    parts, cur, n = [], res, len(z_eval)
    for s in range(0, n, step):
        e = min(s + horizon, n)
        x_f = exog_eval.iloc[s:e] if use_exog else None
        fc = cur.get_forecast(steps=e - s, exog=x_f)
        parts.append(pd.DataFrame({
            "origin": z_eval.index[s], "h": np.arange(1, e - s + 1),
            "pred": np.asarray(fc.predicted_mean)}, index=z_eval.index[s:e]))
        if s + step >= n:        # 마지막 원점은 실제값을 붙일 필요가 없다 (rolling_forecast 와 같음)
            break
        keep = min(step, n - s)
        x_o = exog_eval.iloc[s:s + keep] if use_exog else None
        cur = cur.extend(z_eval.iloc[s:s + keep], exog=x_o)
    return pd.concat(parts)


def metrics_by_horizon(y_true: pd.Series, paths: pd.DataFrame, y_train: pd.Series,
                       m: int = SEASON, use_log: bool = False,
                       buckets: dict | None = None) -> pd.DataFrame:
    """예측 기간별 지표표. buckets 를 주면 구간으로 묶는다.

    예) 일별: buckets=None → h=1..7 각각 / 월별: buckets={"1~12": (1, 12), "13~24": (13, 24)}
    paths 는 rolling_forecast_paths 결과 (모델 척도면 use_log 로 되돌린다).
    """
    if not {"h", "pred"}.issubset(paths.columns):
        raise ValueError("paths 에 h, pred 열이 필요함 (rolling_forecast_paths 결과)")
    pred = from_model_scale(paths["pred"], use_log)
    if buckets is None:
        buckets = {f"h={h}": (h, h) for h in sorted(paths["h"].unique())}
    rows = {}
    for name, (a, b) in buckets.items():
        sel = paths["h"].between(a, b).values
        if not sel.any():
            raise ValueError(f"{name}: 해당 예측 기간의 예측이 없음")
        rows[name] = metrics(y_true, pred[sel], y_train, m)
    return pd.DataFrame(rows).T


def _count_design(X: pd.DataFrame | None, index: pd.DatetimeIndex,
                  y_hist: pd.Series | None = None, lags: tuple = ()) -> pd.DataFrame:
    """음이항 회귀 설계행렬: 상수 + 선형 추세(연 단위) + (일별이면) 요일 더미 + 외생변수 + 지연값.

    지연값은 log1p(y_{t-L}) 이다. L 이 예측 기간 이상이면 예측 시점에 이미 관측된 값이라 누수가 없다.
    """
    D = pd.DataFrame(index=index)
    D["const"] = 1.0
    D["trend_yr"] = (index - pd.Timestamp(START)).days.values / YEAR
    if pd.infer_freq(index[:30]) == "D":           # 일별이면 요일 효과 (월요일 기준)
        for d, nm in enumerate(["tue", "wed", "thu", "fri", "sat", "sun"], start=1):
            D[f"dow_{nm}"] = (index.dayofweek == d).astype(float)
    if X is not None:
        if not X.index.equals(index):
            raise ValueError("외생변수와 목표 시계열의 날짜가 다름")
        D = D.join(X.astype(float))
    for L in lags:
        if y_hist is None:
            raise ValueError("지연값을 쓰려면 y_hist 가 필요함")
        D[f"lag{L}"] = np.log1p(y_hist.shift(L).reindex(index).astype(float))
    if D.isna().any().any():
        raise ValueError("설계행렬에 결측 (지연값에 필요한 과거 자료 부족)")
    leak = [c for c in D.columns if c.endswith("_phase_eda")]
    assert not leak, f"누수 변수 포함: {leak}"
    return D


def fit_negbin(y: pd.Series, X: pd.DataFrame | None = None, lags: tuple = (),
               horizon: int = HORIZON, maxiter: int = 500):
    """음이항(NB2) 회귀를 원 척도 건수에 적합. log 링크라 계수 exp(b) 는 '배율'로 해석한다.

    평균 μ_t = exp(상수 + 추세 + (일별이면 요일) + Xβ + Σ γ_L·log1p(y_{t-L})), 분산 μ + αμ² (α>0 이면 과산포).
    월별 24개월 예측에서는 지연값 없이(lags=()) 달력·분기·방역 변수만으로 적합하는 것이 기본이다.
    지연을 쓰려면 lags 는 모두 horizon 이상이어야 한다: 그래야 h ≤ horizon 예측에 쓰는 지연값이 원점 이전 관측값이다.
    학습 구간 앞부분 max(lags) 개는 지연값이 없어 적합에서 빠진다.
    시간 복잡도: 뉴턴 반복 I 회 × O(n·p²), 공간 O(n·p) (p = 설계행렬 열 수).
    반환: (결과 객체, 수렴 여부). 추정한 과산포 α 는 res.nhis_alpha.
    """
    import statsmodels.api as sm

    if (y < 0).any() or y.isna().any():
        raise ValueError("음이항 회귀는 결측 없는 0 이상 건수가 필요함")
    if lags and min(lags) < horizon:
        raise ValueError(f"지연 {min(lags)} < 예측 기간 {horizon}: 예측 시점에 모르는 값을 쓰게 됨")
    k = max(lags) if lags else 0
    D = _count_design(None if X is None else X.iloc[k:], y.index[k:], y, lags)
    yy = y.iloc[k:].astype(float)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        # 1) Poisson GLM → 2) 보조회귀로 과산포 α 추정 (Cameron–Trivedi) → 3) α 고정 NB GLM(IRLS)
        #    α 와 β 를 함께 뉴턴법으로 푸는 것보다 대규모 건수에서 수치적으로 안정적이다.
        mu = sm.GLM(yy, D, family=sm.families.Poisson()).fit().fittedvalues
        for _ in range(2):
            aux = ((yy - mu) ** 2 - yy) / mu
            alpha = max(float(np.sum(aux * mu) / np.sum(mu ** 2)), 1e-8)
            res = sm.GLM(yy, D, family=sm.families.NegativeBinomial(alpha=alpha)).fit(maxiter=maxiter)
            mu = res.fittedvalues
    converged = bool(res.converged) and np.isfinite(res.params).all()
    if any("converge" in str(x.message).lower() for x in w):
        converged = False
    res.nhis_alpha = alpha
    res.nhis_lags = tuple(lags)
    return res, converged


def predict_negbin(res, index: pd.DatetimeIndex, X: pd.DataFrame | None = None,
                   y_hist: pd.Series | None = None) -> pd.Series:
    """적합한 음이항 회귀로 평균 건수 예측 (원 척도).

    지연값을 쓴 모형이면 y_hist(실제값 전체 시계열)를 넘긴다. y_{t-L} 만 읽으므로
    L ≥ 예측 기간이면 7일 롤링 예측과 같은 정보만 사용한다.
    """
    lags = getattr(res, "nhis_lags", ())
    D = _count_design(X, index, y_hist, lags)
    names = list(res.model.exog_names)
    missing = [c for c in names if c not in D.columns]
    if missing:
        raise ValueError(f"예측용 외생변수에 열이 없음: {missing}")
    return pd.Series(np.asarray(res.predict(D[names])), index=index, name="negbin")


def select_fourier_k(dfm: pd.DataFrame, z_train, z_valid, y_train, y_valid, cand: Candidate,
                     ks=(0, 1, 2, 3), use_covid: bool = True, use_log: bool = True,
                     policy: str = COVID_POLICY) -> pd.DataFrame:
    """같은 SARIMAX 후보에 월별 외생변수의 계절 표현만 바꿔 검증 지표를 비교한다.

    K=0 은 분기 더미(Q2~Q4), K≥1 은 분기 더미 대신 연간 푸리에 sin/cos K쌍(주기 12개월).
    dfm 은 to_monthly() 결과. cand.use_exog 는 True 여야 한다.
    반환 표는 정상성 통과 K 먼저, 그 안에서 검증 MASE 오름차순 (첫 행 = 선택).
    검증 구간 방역 더미는 policy 가정(기본 hold: 학습 마지막 달 상태 유지)을 따른다.
    시간 복잡도: len(ks) × (SARIMAX 적합 + 롤링 예측).
    """
    if not cand.use_exog:
        raise ValueError("푸리에 K 비교에는 use_exog=True 후보가 필요함")
    if not ks:
        raise ValueError("ks 가 비어 있음")
    rows = []
    for k in ks:
        X = policy_exog(make_exog_monthly(dfm, use_covid=use_covid, fourier_k=k), z_train.index[-1], policy)
        X_tr, X_va = X.loc[z_train.index], X.loc[z_valid.index]
        c = Candidate(f"{cand.name} K={k}", cand.order, cand.seasonal_order, True, cand.trend, cand.exog_cols)
        tab, _ = compare_candidates(z_train, z_valid, y_train, y_valid, [c], X_tr, X_va, use_log)
        rows.append(tab.assign(K=k))
    out = pd.concat(rows)
    if "MASE" not in out:
        return out
    # 정상성 통과한 K 를 먼저, 그 안에서 검증 MASE 순 (첫 행이 선택)
    passed = out["정상성 통과"].fillna(False).astype(bool) if "정상성 통과" in out else False
    return out.assign(_p=~passed).sort_values(["_p", "MASE"]).drop(columns="_p")


# ---------------------------------------------------------------------------
# 8. 잔차 진단
# ---------------------------------------------------------------------------
def residual_tests(res, lags=(12, 24), skip: int = SEASON + 1) -> pd.DataFrame:
    """Ljung–Box(자기상관), Jarque–Bera(정규성) 검정. 차분 초기값 구간은 제외."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from scipy import stats

    r = pd.Series(res.resid).iloc[skip:]
    lb = acorr_ljungbox(r, lags=list(lags), model_df=_arma_df(res))   # ARMA 계수 수만 차감
    lb.index = [f"Ljung–Box lag {l}" for l in lags]
    lb = lb.rename(columns={"lb_stat": "통계량", "lb_pvalue": "p"})
    jb = stats.jarque_bera(r)
    lb.loc["Jarque–Bera"] = [jb.statistic, jb.pvalue]
    lb["판정(5%)"] = np.where(lb["p"] < 0.05, "기각", "기각 못함")
    return lb


# ---------------------------------------------------------------------------
# 9. 저장과 그림 설정
# ---------------------------------------------------------------------------
def results_dir(name: str, root: str = "results") -> str:
    path = os.path.join(root, disease_info(name)["slug"])
    os.makedirs(path, exist_ok=True)
    return path


def save_table(df: pd.DataFrame, name: str, fname: str, root: str = "results") -> str:
    path = os.path.join(results_dir(name, root), fname)
    df.to_csv(path, encoding="utf-8-sig")
    return path


def save_fig(fig, name: str, fname: str, root: str = "results", dpi: int = 150) -> str:
    path = os.path.join(results_dir(name, root), fname)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def set_korean_font() -> str | None:
    """설치된 한글 폰트를 찾아 matplotlib 기본 폰트로 지정."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ["NanumGothic", "NanumBarunGothic", "Malgun Gothic", "AppleGothic",
                 "Noto Sans CJK KR", "NanumSquareRound"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    warnings.warn("한글 폰트를 찾지 못했습니다. 그래프 한글이 깨질 수 있습니다 "
                  "(서버: sudo apt install fonts-nanum 후 커널 재시작).")
    return None
