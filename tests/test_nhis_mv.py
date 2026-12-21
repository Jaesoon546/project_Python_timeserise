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


@pytest.mark.parametrize("kind", ["d1", "D7", "D12"])
def test_invert_recovers_actuals(kind):
    """실제 차분값을 역변환하면 실제 수준이 그대로 나와야 한다."""
    Z = _panel()
    W = mv.transform(Z, kind).values
    t = 200
    h = 24                                # 계절 주기보다 긴 경로: 예측값을 이어 쓰는 경우까지 확인
    got = mv._invert(W[t:t + h], Z.values[:t], kind)
    np.testing.assert_allclose(got, Z.values[t:t + h])


def test_transform_rejects_unknown():
    with pytest.raises(ValueError):
        mv.transform(_panel(), "D5")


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


# ---------------------------------------------------------------------------
# 노트북 (10_var_varmax_es.ipynb)
# ---------------------------------------------------------------------------
MV_NOTEBOOK = os.path.join(os.path.dirname(__file__), "..", "notebooks", "10_var_varmax_es.ipynb")


def test_mv_notebook_compiles():
    import nbformat
    nb = nbformat.read(MV_NOTEBOOK, as_version=4)
    for c in nb.cells:
        if c.cell_type == "code":
            compile(c.source, "10_var_varmax_es", "exec")


@pytest.mark.slow
def test_mv_notebook_runs_end_to_end(fake_csv, tmp_path, monkeypatch):
    """합성 데이터로 다변량 노트북 전체 실행 (월별 기준, VARMA 는 시간 때문에 끔, 약 1분)."""
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(MV_NOTEBOOK, as_version=4)
    cell = next(c for c in nb.cells if c.cell_type == "code")
    assert "RUN_VARMA = True" in cell.source and "LOCAL_CSV = None" in cell.source
    cell.source = (cell.source.replace("RUN_VARMA = True", "RUN_VARMA = False")
                   .replace("LOCAL_CSV = None", f"LOCAL_CSV = {os.path.abspath(fake_csv)!r}"))
    monkeypatch.setenv("NHIS_RESULTS", str(tmp_path))
    NotebookClient(nb, timeout=1200, kernel_name="python3",
                   resources={"metadata": {"path": os.path.dirname(MV_NOTEBOOK)}}).execute()
    out = tmp_path / "multivariate"
    expected = {"05_split.csv", "06_stationarity.csv", "07_var_order.csv", "08_granger.csv", "09_johansen.csv",
                "11_valid.csv", "12_rolling_origin_cv.csv", "13_selected.csv", "15_test.csv",
                "16_test_by_horizon.csv", "18_residual_lb.csv", "summary.csv"}
    assert expected <= set(os.listdir(out))
    summary = pd.read_csv(out / "summary.csv", encoding="utf-8-sig")
    assert set(summary["질환"]) == {"감기", "눈병", "천식", "피부염"} and (summary["테스트 MASE"] > 0).all()


# ---------------------------------------------------------------------------
# VARMAX 최적화 예외 처리 (서버에서 난 LinAlgError: Schur decomposition solver error)
# ---------------------------------------------------------------------------
def _small_weekly(n=120, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((n, 2))
    y = np.zeros((n, 2))
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + e[t]
    return pd.DataFrame(y, columns=["a", "b"], index=pd.date_range("2015-01-04", periods=n, freq="W-SUN"))


def _patch_fit(monkeypatch, fail_methods):
    from statsmodels.tsa.statespace.varmax import VARMAX
    orig = VARMAX.fit
    calls = []

    def fake(self, *a, method="lbfgs", **kw):
        calls.append(method)
        if method in fail_methods:
            raise np.linalg.LinAlgError("Schur decomposition solver error.")
        return orig(self, *a, method=method, **kw)

    monkeypatch.setattr(VARMAX, "fit", fake)
    return calls


def test_fit_varmax_falls_back_when_lbfgs_fails(monkeypatch):
    calls = _patch_fit(monkeypatch, {"lbfgs"})
    res, ok, method = mv.fit_varmax(_small_weekly(), (1, 0), maxiter=200)
    assert calls[0] == "lbfgs" and method in ("powell", "nm")
    assert np.isfinite(res.llf)


def test_fit_varmax_raises_clear_error_when_all_fail(monkeypatch):
    _patch_fit(monkeypatch, {"lbfgs", "powell", "nm"})
    with pytest.raises(mv.VarmaxFitError):
        mv.fit_varmax(_small_weekly(), (1, 0), maxiter=50)


def test_drop_constant_cols():
    X = pd.DataFrame({"a": [0.0, 0.0, 0.0], "b": [1.0, 2.0, 3.0]})
    Xf, Xo = mv.drop_constant_cols(X, X.copy())
    assert list(Xf.columns) == ["b"] and list(Xo.columns) == ["b"]
    assert mv.drop_constant_cols(None, None) == (None, None)


def test_varmax_ma_warm_start_not_worse():
    """MA 항이 있으면 VARMAX(p,0) 해에서 다시 시작해 본다 → 로그우도가 기본 시작값만 쓸 때보다 나쁘지 않다."""
    S = _small_weekly(100)
    plain, _, _ = mv.fit_varmax(S, (1, 1), ma_warm_start=False, maxiter=200)
    warm, _, meth = mv.fit_varmax(S, (1, 1), maxiter=200)
    assert warm.llf >= plain.llf - 1e-6
    assert meth in {"lbfgs", "lbfgs→powell", "warm", "warm→powell"}


# --- 후보별 정상성 검증 -----------------------------------------------------------------
def _var1(n=120, a=0.5, seed=3):
    rng = np.random.default_rng(seed)
    k = len(nt.TARGET_COLS)
    x = np.zeros((n, k))
    for t in range(1, n):
        x[t] = a * x[t - 1] + rng.standard_normal(k)
    return pd.DataFrame(x, columns=nt.TARGET_COLS, index=pd.date_range("2014-01-01", periods=n, freq="MS"))


def test_multivariate_diagnostics_var():
    W = _var1()
    d = mv.multivariate_diagnostics(mv.fit_var(W, 1), W)
    assert d["정상성 통과"] and d["입력 정상 계열 수"] == 4 and d["AR 최소근"] > 1
    rw = _var1(a=1.0)
    assert not mv.multivariate_diagnostics(mv.fit_var(rw, 1), rw)["정상성 통과"]


def test_ar_min_root_varmax_matches_var():
    W = _var1(n=100)
    sc = mv.Standardizer(W)
    res, ok, _ = mv.fit_varmax(sc.fwd(W), (1, 0))
    r_var = mv.ar_min_root(mv.fit_var(sc.fwd(W), 1))
    assert abs(mv.ar_min_root(res) - r_var) < 0.2 and mv.ar_min_root(res) > 1
