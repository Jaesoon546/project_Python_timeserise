"""Shared operations for the four pre-specified disease analyses."""
import os
import runpy
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

import nhis_ts as nt


def load_daily(local_csv=None):
    """Prefer an explicit CSV, then the verified server loader, then NHIS_CSV."""
    if local_csv:
        return nt.load_csv(local_csv)
    if Path(nt.NHIS_MODULE).is_file():
        return runpy.run_path(nt.NHIS_MODULE)["load_nhis"]()
    if os.getenv("NHIS_CSV"):
        return nt.load_csv(os.environ["NHIS_CSV"])
    raise FileNotFoundError("공용 nhis.py를 찾지 못했습니다. 개인 실행은 LOCAL_CSV를 지정하세요.")


def design(monthly, candidate, origin, fourier_k=0):
    """Use only nonconstant columns at this origin. Never extrapolate an end date."""
    x = nt.make_exog_monthly(monthly, use_quarter=not candidate.seasonal_order[1],
                             fourier_k=fourier_k, use_covid=True)
    x = nt.policy_exog(x, origin, "hold")
    x = x.loc[:, x.loc[:origin].nunique() > 1]
    if any(col.endswith("_phase_eda") for col in x):
        raise ValueError("EDA 열이 입력에 포함되었습니다.")
    return x


def fit(train, x, candidate):
    if not train.index.equals(x.index):
        raise ValueError("내생·외생변수의 학습 날짜가 다릅니다.")
    z = np.log1p(train)
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        res = SARIMAX(z, exog=x, order=candidate.order,
                      seasonal_order=candidate.seasonal_order,
                      enforce_stationarity=True, enforce_invertibility=True).fit(
                          disp=False, maxiter=200)
    ok = bool(res.mle_retvals.get("converged", False))
    if not ok or not np.isfinite(res.params).all():
        raise ValueError(f"{train.name} {train.index[-1]:%Y-%m} {candidate.name} 수렴·계수 확인 필요")
    return res, " | ".join(sorted({str(w.message) for w in log}))


def diagnostics(res, train, x, candidate):
    diag = nt.sarimax_diagnostics(res, candidate, np.log1p(train), x)
    # Use chapter 9's fixed residual window, not the variable skip in chapter 7.
    lb12, lb24, jb = nt.residual_tests(res, skip=13)["p"]
    roots = np.abs(np.r_[res.arroots, res.maroots])
    ok = bool(res.mle_retvals.get("converged", False))
    passed = (ok and diag["정상성 통과"] and np.isfinite(roots).all()
              and (roots > 1.000001).all() and min(lb12, lb24, jb) >= .05
              and np.isfinite([lb12, lb24, jb]).all())
    return {**diag, "수렴": ok, "MA 최소근": min(abs(res.maroots), default=np.nan),
            "LB12 p": lb12, "LB24 p": lb24, "JB p": jb, "종합 통과": bool(passed)}


def forecast(res, x):
    last = res.model.data.row_labels[-1]
    steps = len(x) if 1 <= len(x) <= 24 else 24
    expected = pd.date_range(last + pd.offsets.MonthBegin(), periods=steps, freq="MS")
    if not x.index.equals(expected):
        raise ValueError("예측 원점 다음 달부터 1~24개월 연속이어야 합니다.")
    fc = res.get_forecast(steps=steps, exog=x)
    ci = np.asarray(fc.conf_int(alpha=.05))
    table = pd.DataFrame({"pred": np.asarray(fc.predicted_mean),
                          "lower": ci[:, 0], "upper": ci[:, 1]}, index=expected)
    table = np.expm1(table)
    if not np.isfinite(table).all().all() or (table.pred < 0).any():
        raise ValueError("예측값의 유한성·부호를 확인하세요.")
    return table


def validation(y, monthly, candidate, fourier_k=0):
    """No test observations allowed. Reuse the 80-month fit for chapter 7."""
    expected = pd.date_range("2014-01", periods=104, freq="MS")
    if not y.index.equals(expected) or not monthly.index.equals(expected):
        raise ValueError("검증 입력은 2014-01~2022-08만 허용합니다.")
    rows = []
    for origin in nt.CV_ORIGINS:
        train = y.loc[:origin]
        truth = y.iloc[len(train):len(train)+24]
        end = train.index[-1]
        x = design(monthly.loc[:truth.index[-1]], candidate, end, fourier_k)
        res, log = fit(train, x.iloc[:len(train)], candidate)
        pred = forecast(res, x.iloc[len(train):len(train)+24])
        base = nt.seasonal_naive_origin(y, truth.index)
        rows.append({"원점": end.date(), "모형": candidate.name,
                     **nt.metrics(truth, pred.pred, train),
                     "기준 MASE": nt.metrics(truth, base, train)["MASE"],
                     "적합 경고": log, "수렴": True})
    if len(train) != 80 or len(rows) != 3:
        raise ValueError("팀 공통 원점과 학습 개월 수를 확인하세요.")
    diag = diagnostics(res, train, x.iloc[:len(train)], candidate)
    return pd.DataFrame(rows), diag, res
