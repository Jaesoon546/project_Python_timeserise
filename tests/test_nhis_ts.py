"""공통 모듈 단위 테스트 (합성 데이터 사용, 실제 데이터 불필요)."""
import numpy as np
import pandas as pd
import pytest

import nhis_ts as nt


# --- 로딩·검증 -------------------------------------------------------------
def test_synthetic_matches_table_layout(fake_df):
    assert fake_df.shape == nt.EXPECTED_SHAPE
    nt.validate(fake_df)


def test_load_csv_roundtrip(fake_df, fake_csv):
    back = nt.load_csv(fake_csv)
    pd.testing.assert_frame_equal(back[nt.TARGET_COLS], fake_df[nt.TARGET_COLS])
    assert back[nt.DATE_COL].dtype.kind == "M"


@pytest.mark.parametrize("label, breaker", [
    ("행 누락", lambda d: d.drop(index=3)),
    ("결측", lambda d: d.assign(**{nt.TARGET_COLS[0]: d[nt.TARGET_COLS[0]].where(d.index != 3)})),
    ("음수", lambda d: d.assign(**{nt.TARGET_COLS[1]: d[nt.TARGET_COLS[1]].where(d.index != 3, -5)})),
    ("열 누락", lambda d: d.drop(columns=[nt.PHASE_COLS[0]]).assign(extra=0)),
    ("날짜 중복", lambda d: d.assign(**{nt.DATE_COL: d[nt.DATE_COL].where(d.index != 4, d[nt.DATE_COL][3])})),
])
def test_validate_rejects(fake_df, label, breaker):
    with pytest.raises(ValueError):
        nt.validate(breaker(fake_df.copy()))


def test_prepare_sets_daily_index(fake_df):
    df = nt.prepare(fake_df)
    assert df.index.freqstr == "D" and df.index.is_monotonic_increasing
    assert nt.DATE_COL not in df.columns


def test_disease_info_rejects_unknown():
    assert nt.disease_info("감기")["slug"] == "cold"
    with pytest.raises(ValueError):
        nt.disease_info("독감")


def test_check_environment():
    table = nt.check_environment(strict=False)
    assert set(table.index) == set(nt.REQUIRED_PACKAGES)
    assert table["통과"].all()
    assert nt._version_tuple("2.1.0rc1") == (2, 1, 0)


# --- 분할·외생변수 ---------------------------------------------------------
def test_split_covers_without_overlap(fake_df):
    y = nt.prepare(fake_df)[nt.TARGET_COLS[0]]
    tr, va, te = nt.split(y)
    assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()
    assert (len(tr), len(va), len(te)) == (3165, 365, 366)
    assert len(tr) + len(va) + len(te) == len(y)


def test_exog_has_no_leak_and_known_values(fake_df):
    df = nt.prepare(fake_df)
    X = nt.make_exog(df)
    assert not any("phase" in c for c in X.columns)
    assert X.notna().all().all()
    assert X.loc["2015-01-01", "hol_weekday"] == 1          # 목요일 신정
    assert X.loc["2020-03-01", "covid"] == 1 and X.loc["2023-03-01", "covid"] == 0
    assert "covid" not in nt.make_exog(df, use_covid=False).columns


def test_log_scale_roundtrip():
    y = pd.Series([0.0, 10.0, 12345.0])
    np.testing.assert_allclose(nt.from_model_scale(nt.to_model_scale(y, True), True), y)
    assert nt.to_model_scale(y, False).equals(y)


# --- 지표·기준 --------------------------------------------------------------
def test_metrics_known_values():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    y_true = pd.Series([10.0, 20, 30, 40], index=idx)
    y_pred = pd.Series([12.0, 18, 33, 40], index=idx)
    y_train = pd.Series(np.arange(0, 30, 1.0))               # lag7 차이가 모두 7 → 분모 7
    m = nt.metrics(y_true, y_pred, y_train)
    assert m["MAE"] == pytest.approx(7 / 4)
    assert m["RMSE"] == pytest.approx(np.sqrt(17 / 4))
    assert m["WAPE(%)"] == pytest.approx(7 / 100 * 100)
    assert m["MASE"] == pytest.approx((7 / 4) / 7)


def test_metrics_errors():
    idx = pd.date_range("2020-01-01", periods=3, freq="D")
    with pytest.raises(ValueError):           # 날짜가 겹치지 않음
        nt.metrics(pd.Series([1.0, 2, 3], index=idx), pd.Series([1.0], index=[pd.Timestamp("2030-01-01")]),
                   pd.Series(np.arange(20.0)))
    with pytest.raises(ValueError):           # 분모 0
        nt.metrics(pd.Series([1.0, 2, 3], index=idx), pd.Series([1.0, 2, 3], index=idx), pd.Series(np.ones(20)))


def test_seasonal_naive(fake_df):
    y = nt.prepare(fake_df)[nt.TARGET_COLS[0]]
    _, va, _ = nt.split(y)
    base = nt.seasonal_naive(y, va.index)
    assert (base.values == y.shift(7).loc[va.index].values).all()
    with pytest.raises(ValueError):
        nt.seasonal_naive(y, y.index[:3])     # 앞쪽 7일은 과거 값이 없음


# --- 검정·모형 --------------------------------------------------------------
def test_stationarity_table(fake_df):
    z = nt.to_model_scale(nt.prepare(fake_df)[nt.TARGET_COLS[1]], True).iloc[:800]
    tab = nt.stationarity_table(z)
    assert len(tab) == 4
    assert tab[["ADF p", "KPSS p"]].apply(lambda s: s.between(0, 1)).all().all()
    assert nt._judge(0.01, 0.5).startswith("정상") and nt._judge(0.5, 0.01).startswith("비정상")


@pytest.fixture(scope="module")
def small_fit(fake_df):
    df = nt.prepare(fake_df)
    z = nt.to_model_scale(df[nt.TARGET_COLS[0]], True)
    X = nt.make_exog(df)
    (ztr, zva, _), (Xtr, Xva, _) = nt.split(z), nt.split(X)
    cand = nt.Candidate("t", (1, 0, 0), (0, 1, 1, 7), use_exog=True)
    res, ok = nt.fit_sarimax(ztr.iloc[-400:], cand, Xtr.iloc[-400:])
    return res, ok, zva, Xva


def test_rolling_forecast_dates_and_interval(small_fit):
    res, ok, zva, Xva = small_fit
    assert ok
    fc = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30], alpha=0.05)
    assert fc.index.equals(zva.index[:30])
    assert (fc["lower"] <= fc["pred"]).all() and (fc["pred"] <= fc["upper"]).all()
    point = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30])
    np.testing.assert_allclose(point.values, fc["pred"].values)


def test_residual_tests(small_fit):
    tab = nt.residual_tests(small_fit[0])
    assert list(tab.index) == ["Ljung–Box lag 7", "Ljung–Box lag 14", "Ljung–Box lag 28", "Jarque–Bera"]
    assert tab["p"].between(0, 1).all()


def test_compare_candidates_validation(fake_df):
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[0]]
    z = nt.to_model_scale(y, True)
    (ytr, yva, _), (ztr, zva, _) = nt.split(y), nt.split(z)
    with pytest.raises(ValueError):
        nt.compare_candidates(ztr, zva, ytr, yva, [])
    dup = [nt.Candidate("a", (1, 0, 0)), nt.Candidate("a", (0, 0, 1))]
    with pytest.raises(ValueError):
        nt.compare_candidates(ztr, zva, ytr, yva, dup)
    with pytest.raises(ValueError):
        nt.compare_candidates(ztr, zva, ytr, yva, [nt.Candidate("x", (1, 0, 0), use_exog=True)])


def test_compare_candidates_ranks(fake_df):
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[1]]
    z = nt.to_model_scale(y, True)
    X = nt.make_exog(df)
    (ytr, yva, _), (ztr, zva, _), (Xtr, Xva, _) = nt.split(y), nt.split(z), nt.split(X)
    cands = [nt.Candidate("SARIMA", (1, 0, 0), (0, 1, 1, 7)),
             nt.Candidate("SARIMAX", (1, 0, 0), (0, 1, 1, 7), use_exog=True)]
    tab, fitted = nt.compare_candidates(ztr.iloc[-500:], zva.iloc[:56], ytr.iloc[-500:], yva.iloc[:56],
                                        cands, Xtr.iloc[-500:], Xva.iloc[:56])
    assert set(tab.index) == {"SARIMA", "SARIMAX"} and set(fitted) == {"SARIMA", "SARIMAX"}
    assert tab["MASE"].is_monotonic_increasing


def test_save_helpers(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = nt.save_table(pd.DataFrame({"a": [1]}), "천식", "t.csv", str(tmp_path))
    assert p.endswith("asthma/t.csv") and pd.read_csv(p, encoding="utf-8-sig").shape == (1, 2)
    fig, _ = plt.subplots()
    assert nt.save_fig(fig, "천식", "f.png", str(tmp_path)).endswith(".png")
    plt.close(fig)


@pytest.mark.parametrize("convert", [
    lambda s: s.astype("datetime64[s]"),                       # 서버 MySQL 조회 결과 (pandas 2+)
    lambda s: s.astype("datetime64[ms]"),
    lambda s: s.dt.strftime("%Y-%m-%d"),                       # 문자열
    lambda s: s.dt.date,                                       # datetime.date 객체
    lambda s: s.dt.tz_localize("Asia/Seoul"),                  # 타임존 포함
])
def test_validate_accepts_any_date_dtype(fake_df, convert):
    df = fake_df.copy()
    df[nt.DATE_COL] = convert(df[nt.DATE_COL])
    nt.validate(df)
    out = nt.prepare(df)
    assert out.index[0] == pd.Timestamp(nt.START) and len(out) == 3896


def test_validate_message_names_missing_date(fake_df):
    df = fake_df.copy()
    df.loc[10, nt.DATE_COL] = pd.Timestamp("2030-01-01")
    with pytest.raises(ValueError, match="2014-01-11"):
        nt.validate(df)


# --- 참고논문 기반 보강: 예측 기간별 지표, 음이항 회귀, 푸리에 K 선택 ---
def test_rolling_forecast_paths_matches_rolling(small_fit):
    res, ok, zva, Xva = small_fit
    paths = nt.rolling_forecast_paths(res, zva.iloc[:30], Xva.iloc[:30])
    assert set(paths["h"]) == set(range(1, 8))
    assert (paths["h"] == 1).sum() == len(range(0, 30, nt.STEP))
    assert paths.index.max() <= zva.index[29]          # 평가 구간 밖 예측 없음
    point = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30])
    np.testing.assert_allclose(paths["pred"].values, point.values)   # step == horizon 이면 동일
    with pytest.raises(ValueError):
        nt.rolling_forecast_paths(res, zva.iloc[:30], None)


def test_metrics_by_horizon(small_fit, fake_df):
    res, ok, zva, Xva = small_fit
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[0]]
    ytr, yva, _ = nt.split(y)
    paths = nt.rolling_forecast_paths(res, zva.iloc[:56], Xva.iloc[:56])
    tab = nt.metrics_by_horizon(yva, paths, ytr, use_log=True)
    assert list(tab.index) == [f"h={h}" for h in range(1, 8)] and tab["n"].sum() == 56
    b = nt.metrics_by_horizon(yva, paths, ytr, use_log=True, buckets={"1~3": (1, 3), "4~7": (4, 7)})
    assert list(b["n"]) == [24, 32]
    with pytest.raises(ValueError):
        nt.metrics_by_horizon(yva, paths, ytr, use_log=True, buckets={"x": (8, 9)})
    with pytest.raises(ValueError):
        nt.metrics_by_horizon(yva, paths.drop(columns="h"), ytr)


def test_negbin_fits_and_beats_baseline(fake_df):
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[2]]
    X = nt.make_exog(df)
    (ytr, yva, _), (Xtr, Xva, _) = nt.split(y), nt.split(X)
    res, ok = nt.fit_negbin(ytr, Xtr)
    assert ok and res.nhis_alpha > 0
    assert {"dow_mon"}.isdisjoint(res.model.exog_names) and "dow_sun" in res.model.exog_names
    pred = nt.predict_negbin(res, yva.index, Xva, y)
    assert pred.index.equals(yva.index) and (pred > 0).all()
    base = nt.seasonal_naive(y, yva.index)
    assert nt.metrics(yva, pred, ytr)["MASE"] < nt.metrics(yva, base, ytr)["MASE"]


def test_negbin_rejects_bad_input(fake_df):
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[0]].iloc[:400]
    with pytest.raises(ValueError):
        nt.fit_negbin(y, lags=(1, 7))                  # 지연 < 예측 기간 → 누수
    with pytest.raises(ValueError):
        nt.fit_negbin(-y)
    res, _ = nt.fit_negbin(y, lags=(7,))
    with pytest.raises(ValueError):
        nt.predict_negbin(res, y.index[-10:])           # 지연값용 y_hist 없음
    leak = pd.DataFrame({"x_phase_eda": 1.0}, index=y.index)
    with pytest.raises(AssertionError):
        nt.fit_negbin(y, leak, lags=())


def test_select_fourier_k(fake_df):
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[1]]
    z = nt.to_model_scale(y, True)
    (ytr, yva, _), (ztr, zva, _) = nt.split(y), nt.split(z)
    cand = nt.Candidate("SX", (1, 0, 0), (0, 1, 1, 7), use_exog=True)
    tab = nt.select_fourier_k(df, ztr.iloc[-400:], zva.iloc[:28], ytr.iloc[-400:], yva.iloc[:28],
                              cand, ks=(1, 2))
    assert sorted(tab["K"]) == [1, 2] and tab["MASE"].is_monotonic_increasing
    with pytest.raises(ValueError):
        nt.select_fourier_k(df, ztr, zva, ytr, yva, nt.Candidate("S", (1, 0, 0)))
