"""공통 모듈 단위 테스트 (실제 데이터 없이 합성 데이터로 실행)."""
import os, sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import nhis_ts as nt  # noqa: E402


@pytest.fixture(scope="module")
def fake_df():
    idx = pd.date_range(nt.START, nt.END, freq="D")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({nt.DATE_COL: idx})
    t = np.arange(len(idx))
    for i, col in enumerate(nt.TARGET_COLS):
        base = 1000 * (i + 1) * (1.5 + np.sin(2 * np.pi * t / 365.25))
        df[col] = np.round(base * np.where(idx.dayofweek >= 5, 0.3, 1.0) + rng.normal(0, 20, len(t))).clip(0)
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    hol = np.zeros(len(idx), int); hol[::60] = 1
    df["is_holiday"] = hol
    df["is_before_holiday"] = ((np.roll(hol, -1) == 1) & (hol == 0)).astype(int)
    df["is_after_holiday"] = ((np.roll(hol, 1) == 1) & (hol == 0)).astype(int)
    df["holiday_name"] = np.where(hol == 1, "휴일", "없음")
    for c in nt.PHASE_COLS:
        df[c] = 1
    for k in range(24 - df.shape[1]):
        df[f"extra{k}"] = 0
    return df


def test_validate_ok(fake_df):
    nt.validate(fake_df)


@pytest.mark.parametrize("breaker", [
    lambda d: d.drop(index=3),
    lambda d: d.assign(**{nt.TARGET_COLS[0]: d[nt.TARGET_COLS[0]].where(d.index != 3)}),
    lambda d: d.assign(**{nt.TARGET_COLS[1]: d[nt.TARGET_COLS[1]].where(d.index != 3, -5)}),
])
def test_validate_rejects(fake_df, breaker):
    with pytest.raises(ValueError):
        nt.validate(breaker(fake_df.copy()))


def test_split_covers_without_overlap(fake_df):
    y = nt.prepare(fake_df)[nt.TARGET_COLS[0]]
    tr, va, te = nt.split(y)
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()
    assert len(tr) + len(va) + len(te) == len(y)
    assert len(te) == 366


def test_exog_has_no_leak(fake_df):
    X = nt.make_exog(nt.prepare(fake_df))
    assert not any("phase" in c for c in X.columns)
    assert X.notna().all().all()


def test_metrics_and_naive(fake_df):
    y = nt.prepare(fake_df)[nt.TARGET_COLS[0]]
    tr, va, _ = nt.split(y)
    m = nt.metrics(va, va, tr)
    assert m["MAE"] == 0 and m["MASE"] == 0
    base = nt.seasonal_naive(y, va.index)
    assert (base.values == y.shift(7).loc[va.index].values).all()


def test_rolling_forecast_dates(fake_df):
    df = nt.prepare(fake_df)
    z = nt.to_model_scale(df[nt.TARGET_COLS[0]], True)
    X = nt.make_exog(df)
    (ztr, zva, _), (Xtr, Xva, _) = nt.split(z), nt.split(X)
    cand = nt.Candidate("t", (1, 0, 0), (0, 1, 1, 7), use_exog=True)
    res, _ = nt.fit_sarimax(ztr.iloc[-400:], cand, Xtr.iloc[-400:])
    fc = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30], alpha=0.05)
    assert fc.index.equals(zva.index[:30])
    assert (fc["lower"] <= fc["pred"]).all() and (fc["pred"] <= fc["upper"]).all()
