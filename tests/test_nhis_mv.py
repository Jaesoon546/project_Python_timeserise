"""nhis_mv 단위 테스트 (합성 데이터, 실제 데이터 불필요)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import nhis_ts as nt  # noqa: E402
import nhis_mv as mv  # noqa: E402


def _panel(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2014-01-01", periods=n, freq="D")
    dow = np.tile([1.0, 0.8, 0.8, 0.8, 0.9, 0.4, 0.2], n // 7 + 1)[:n]
    base = np.log(1000 * dow)
    Z = pd.DataFrame({c: base + 0.05 * rng.standard_normal(n) + i for i, c in enumerate(nt.TARGET_COLS)}, index=idx)
    return Z


@pytest.mark.parametrize("kind", ["d1", "D7"])
def test_invert_recovers_actuals(kind):
    """실제 차분값을 역변환하면 실제 수준이 그대로 나와야 한다."""
    Z = _panel()
    W = mv.transform(Z, kind).values
    t = 200
    got = mv._invert(W[t:t + 7], Z.values[:t], kind)
    np.testing.assert_allclose(got, Z.values[t:t + 7])


def test_transform_rejects_unknown():
    with pytest.raises(ValueError):
        mv.transform(_panel(), "D12")


@pytest.mark.parametrize("kind", ["level", "D7"])
def test_var_rolling_uses_only_past(kind):
    """평가 구간의 미래 값을 바꿔도 이미 나온 예측은 변하지 않아야 한다 (누수 없음)."""
    Z = _panel()
    res = mv.fit_var(mv.transform(Z, kind).iloc[:300], 3)
    ev = Z.index[300:342]
    a = mv.var_rolling_forecast(res, Z, ev, kind)["pred"]
    Z2 = Z.copy()
    Z2.iloc[321:] += 5.0                 # 셋째 원점(321) 이후 값을 크게 바꾼다
    b = mv.var_rolling_forecast(res, Z2, ev, kind)["pred"]
    pd.testing.assert_frame_equal(a.iloc[:21], b.iloc[:21])
    assert not np.allclose(a.iloc[21:].values, b.iloc[21:].values)


def test_var_rolling_rejects_gaps():
    Z = _panel()
    res = mv.fit_var(Z.iloc[:300], 2)
    with pytest.raises(ValueError):
        mv.var_rolling_forecast(res, Z, Z.index[[300, 302]])


def test_es_rolling_uses_only_past():
    Z = _panel()
    z = Z.iloc[:, 0]
    r = mv.fit_es(z.iloc[:300], "HWES")
    ev = z.index[300:342]
    a = mv.es_rolling_forecast(r, z, ev)
    z2 = z.copy()
    z2.iloc[314:] += 3.0
    b = mv.es_rolling_forecast(r, z2, ev)
    pd.testing.assert_series_equal(a.iloc[:14], b.iloc[:14])


def test_es_known_reproduces_fit():
    """고정 파라미터로 다시 필터링한 적합값이 원래 적합값과 같아야 한다."""
    z = _panel().iloc[:300, 0]
    r = mv.fit_es(z, "HWES")
    r2 = mv._es_known(r, z)
    np.testing.assert_allclose(r.fittedvalues.values, r2.fittedvalues.values, rtol=1e-6)


def test_weekly_split_excludes_boundary_weeks():
    idx = pd.date_range(nt.START, nt.END, freq="D")
    Y = pd.DataFrame({"a": 1.0}, index=idx)
    W = mv.to_weekly(Y)
    assert (W["a"] == 7).all()                       # 7일이 다 있는 주만
    tr, va, te = mv.split_weekly(W)
    for part, (a, b) in zip((tr, va, te), nt.SPLIT.values()):
        assert (part.index - pd.Timedelta(days=6)).min() >= pd.Timestamp(a)
        assert part.index.max() <= pd.Timestamp(b)
    assert len(tr) + len(va) + len(te) < len(W)      # 경계 주는 빠짐


def test_week_aligned_index():
    days = pd.date_range("2023-09-01", "2023-09-30", freq="D")   # 금요일 시작
    keep = mv.week_aligned_index(days)
    assert keep[0] == pd.Timestamp("2023-09-04") and keep[0].dayofweek == 0
    assert keep[-1] == pd.Timestamp("2023-09-24") and len(keep) == 21


def test_standardizer_roundtrip():
    Z = _panel()
    sc = mv.Standardizer(Z.iloc[:200])
    pd.testing.assert_frame_equal(sc.inv(sc.fwd(Z)), Z)
