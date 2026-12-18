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
    assert (len(tr), len(va), len(te)) == (2435, 730, 731)       # 일별 인덱스에도 같은 날짜 경계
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
    m = nt.metrics(y_true, y_pred, y_train, m=7)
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
    fc = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30], horizon=7, step=7, alpha=0.05)
    assert fc.index.equals(zva.index[:30])
    assert (fc["lower"] <= fc["pred"]).all() and (fc["pred"] <= fc["upper"]).all()
    point = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30], horizon=7, step=7)
    np.testing.assert_allclose(point.values, fc["pred"].values)


def test_residual_tests(small_fit):
    tab = nt.residual_tests(small_fit[0], lags=(7, 14, 28), skip=8)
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
    paths = nt.rolling_forecast_paths(res, zva.iloc[:30], Xva.iloc[:30], horizon=7, step=7)
    assert set(paths["h"]) == set(range(1, 8))
    assert (paths["h"] == 1).sum() == len(range(0, 30, 7))
    assert paths.index.max() <= zva.index[29]          # 평가 구간 밖 예측 없음
    point = nt.rolling_forecast(res, zva.iloc[:30], Xva.iloc[:30], horizon=7, step=7)
    np.testing.assert_allclose(paths["pred"].values, point.values)   # step == horizon 이면 동일
    with pytest.raises(ValueError):
        nt.rolling_forecast_paths(res, zva.iloc[:30], None)


def test_metrics_by_horizon(small_fit, fake_df):
    res, ok, zva, Xva = small_fit
    df = nt.prepare(fake_df)
    y = df[nt.TARGET_COLS[0]]
    ytr, yva, _ = nt.split(y)
    paths = nt.rolling_forecast_paths(res, zva.iloc[:56], Xva.iloc[:56], horizon=7, step=7)
    tab = nt.metrics_by_horizon(yva, paths, ytr, m=7, use_log=True)
    assert list(tab.index) == [f"h={h}" for h in range(1, 8)] and tab["n"].sum() == 56
    b = nt.metrics_by_horizon(yva, paths, ytr, m=7, use_log=True, buckets={"1~3": (1, 3), "4~7": (4, 7)})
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
        nt.fit_negbin(y, lags=(1, 7), horizon=7)       # 지연 < 예측 기간 → 누수
    with pytest.raises(ValueError):
        nt.fit_negbin(-y)
    res, _ = nt.fit_negbin(y, lags=(7,), horizon=7)
    with pytest.raises(ValueError):
        nt.predict_negbin(res, y.index[-10:])           # 지연값용 y_hist 없음
    leak = pd.DataFrame({"x_phase_eda": 1.0}, index=y.index)
    with pytest.raises(AssertionError):
        nt.fit_negbin(y, leak, lags=())


def test_select_fourier_k(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[1]]
    z = nt.to_model_scale(y, True)
    (ytr, yva, _), (ztr, zva, _) = nt.split(y), nt.split(z)
    cand = nt.Candidate("AX", (1, 0, 0), use_exog=True, trend="c")
    tab = nt.select_fourier_k(fake_dfm, ztr, zva, ytr, yva, cand, ks=(0, 2))
    assert sorted(tab["K"]) == [0, 2] and tab["MASE"].is_monotonic_increasing
    with pytest.raises(ValueError):
        nt.select_fourier_k(fake_dfm, ztr, zva, ytr, yva, nt.Candidate("S", (1, 0, 0)))


# --- 월별 기준 (12/17 팀 확정) ----------------------------------------------
@pytest.fixture(scope="module")
def fake_dfm(fake_df):
    return nt.to_monthly(nt.prepare(fake_df))


def test_to_monthly_shape_and_sums(fake_df, fake_dfm):
    df = nt.prepare(fake_df)
    assert fake_dfm.shape[0] == nt.N_MONTHS and fake_dfm.index.freqstr == "MS"
    c = nt.TARGET_COLS[0]
    assert fake_dfm.loc["2016-02-01", c] == df.loc["2016-02", c].sum()
    assert fake_dfm.loc["2016-02-01", "n_days"] == 29                        # 윤년
    assert (fake_dfm["n_workdays"] + fake_dfm["n_holiday_weekday"] <= fake_dfm["n_days"]).all()
    feb = df.loc["2015-02"]
    assert fake_dfm.loc["2015-02-01", "n_holiday_weekday"] == ((feb["is_holiday"] == 1) & (feb["is_weekend"] == 0)).sum()


def test_to_monthly_rejects(fake_df):
    df = nt.prepare(fake_df)
    with pytest.raises(ValueError):
        nt.to_monthly(df.iloc[:-3])                  # 마지막 달 불완전
    with pytest.raises(ValueError):
        nt.to_monthly(df.drop(columns=["is_holiday"]))


def test_monthly_split_lengths(fake_dfm):
    tr, va, te = nt.split(fake_dfm[nt.TARGET_COLS[0]])
    assert (len(tr), len(va), len(te)) == (80, 24, 24)
    assert va.index[0] == pd.Timestamp("2020-09-01") and te.index[-1] == pd.Timestamp("2024-08-01")


def test_make_exog_monthly(fake_dfm):
    X = nt.make_exog_monthly(fake_dfm)
    assert list(X.columns) == ["Q2", "Q3", "Q4", "workdays", "covid"]
    assert X.loc["2020-02-01", "covid"] == 0 and X.loc["2020-03-01", "covid"] == 1
    assert X.loc["2022-04-01", "covid"] == 1 and X.loc["2022-05-01", "covid"] == 0
    assert X.loc["2014-07-01", ["Q2", "Q3", "Q4"]].tolist() == [0, 1, 0]
    F = nt.make_exog_monthly(fake_dfm, fourier_k=2, use_covid=False)
    assert list(F.columns) == ["sin1", "cos1", "sin2", "cos2", "workdays"]
    np.testing.assert_allclose(F["sin1"].iloc[:12].values, F["sin1"].iloc[12:24].values, atol=1e-12)
    with pytest.raises(ValueError):
        nt.make_exog_monthly(fake_dfm.drop(columns=["n_clinic_days"]))


def test_clinic_days_definition(fake_df, fake_dfm):
    """진료일수 = 월~토 중 공휴일 아닌 날 (토요일 포함, 일요일·공휴일 제외), 모형 변수는 − 25."""
    df = nt.prepare(fake_df)
    may = df.loc["2016-05"]
    expect = ((may["is_holiday"] == 0) & (may.index.dayofweek != 6)).sum()
    assert fake_dfm.loc["2016-05-01", "n_clinic_days"] == expect
    assert (fake_dfm["n_clinic_days"] >= fake_dfm["n_workdays"]).all()
    X = nt.make_exog_monthly(fake_dfm)
    np.testing.assert_allclose(X["workdays"], fake_dfm["n_clinic_days"] - 25.0)
    assert abs(X["workdays"].mean()) < 1.5               # 월평균 약 25일 → 중심화 후 평균 0 근처


def test_seasonal_naive_origin(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[0]]
    _, va, _ = nt.split(y)
    base = nt.seasonal_naive_origin(y, va.index)
    last = y.loc["2019-09-01":"2020-08-01"].values
    np.testing.assert_array_equal(base.values, np.concatenate([last, last]))   # 13~24개월도 원점 이전 값
    with pytest.raises(ValueError):
        nt.seasonal_naive_origin(y, y.index[5:10])


def test_exog_for(fake_dfm):
    X = nt.make_exog_monthly(fake_dfm)
    assert nt.exog_for(nt.Candidate("a", (1, 0, 0)), X) is None
    sub = nt.exog_for(nt.Candidate("b", (1, 0, 0), use_exog=True, exog_cols=("workdays", "covid")), X)
    assert list(sub.columns) == ["workdays", "covid"]
    with pytest.raises(ValueError):
        nt.exog_for(nt.Candidate("c", (1, 0, 0), use_exog=True, exog_cols=("없음",)), X)


def test_monthly_compare_one_shot_and_horizon(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[0]]
    z = nt.to_model_scale(y, True)
    X = nt.make_exog_monthly(fake_dfm, fourier_k=2)
    (ytr, yva, _), (ztr, zva, _), (Xtr, Xva, _) = nt.split(y), nt.split(z), nt.split(X)
    cands = [nt.Candidate("SARIMA", (1, 0, 0), (0, 1, 1, 12)),
             nt.Candidate("SX", (1, 0, 0), (0, 1, 1, 12), use_exog=True, exog_cols=("workdays", "covid"))]
    tab, fitted = nt.compare_candidates(ztr, zva, ytr, yva, cands, Xtr, Xva)
    assert set(tab.index) == {"SARIMA", "SX"} and (tab["n"] == 24).all()
    paths = nt.rolling_forecast_paths(fitted["SARIMA"], zva)
    assert paths["origin"].nunique() == 1 and list(paths["h"]) == list(range(1, 25))   # 한 원점, 24개월
    h = nt.metrics_by_horizon(yva, paths, ytr, use_log=True, buckets={"1~12": (1, 12), "13~24": (13, 24)})
    assert list(h["n"]) == [12, 12]
    res, ok = nt.fit_negbin(ytr, Xtr)
    assert ok and "dow_tue" not in res.model.exog_names                  # 월별이면 요일 더미 없음
    assert (nt.predict_negbin(res, yva.index, Xva) > 0).all()


def test_rolling_origin_cv(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[3]]
    cands = [nt.Candidate("SARIMA", (1, 0, 0), (0, 1, 1, 12)),
             nt.Candidate("SX", (1, 0, 0), (0, 1, 1, 12), use_exog=True, exog_cols=("workdays", "covid"))]
    per, mean = nt.rolling_origin_cv(y, cands, fake_dfm)
    assert set(per["원점"].astype(str)) == {"2018-08-31", "2019-08-31", "2020-08-31"}
    assert (mean["원점 수"] == 3).all() and "기준: 전년 같은 달" in mean.index
    assert mean["MASE"].is_monotonic_increasing
    with pytest.raises(ValueError):                  # 예측이 테스트 구간과 겹치는 원점
        nt.rolling_origin_cv(y, cands, fake_dfm, origins=("2021-08-31",))


# --- 방역 가정 (12/18 팀 확정: 예측 구간은 원점 상태 유지) ---------------------------
def test_policy_exog(fake_dfm):
    X = nt.make_exog_monthly(fake_dfm)
    o = pd.Timestamp("2020-08-01")
    held = nt.policy_exog(X, o)                                # 기본 hold
    pd.testing.assert_frame_equal(held.loc[:o], X.loc[:o])     # 원점까지는 그대로
    assert (held.loc[held.index > o, "covid"] == X.loc[o, "covid"]).all()
    assert X.loc["2020-09-01":"2022-08-01", "covid"].sum() == 20   # 실제 일정은 검증 24개월 중 20개월
    pd.testing.assert_frame_equal(nt.policy_exog(X, o, "actual"), X)
    assert "covid" not in nt.policy_exog(X, o, "omit")
    assert nt.policy_exog(None, o) is None
    with pytest.raises(ValueError):
        nt.policy_exog(X, o, "unknown")


def _flip_future_covid(dfm, after):
    """after 이후 달의 방역 일수를 뒤집은 복사본 (원점 이후 실제 일정이 달랐다고 가정)."""
    out = dfm.copy()
    later = out.index > pd.Timestamp(after)
    out.loc[later, "covid_days"] = out.loc[later, "n_days"] - out.loc[later, "covid_days"]
    return out


def test_validation_does_not_see_future_covid(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[3]]
    z = nt.to_model_scale(y, True)
    (ytr, yva, _), (ztr, zva, _) = nt.split(y), nt.split(z)
    cand = nt.Candidate("AX", (1, 0, 0), use_exog=True, trend="c")
    other = _flip_future_covid(fake_dfm, ytr.index[-1])
    a = nt.select_fourier_k(fake_dfm, ztr, zva, ytr, yva, cand, ks=(0,))
    b = nt.select_fourier_k(other, ztr, zva, ytr, yva, cand, ks=(0,))
    pd.testing.assert_frame_equal(a, b)
    c = nt.select_fourier_k(other, ztr, zva, ytr, yva, cand, ks=(0,), policy="actual")
    assert not np.isclose(a["MASE"].iloc[0], c["MASE"].iloc[0])    # actual 은 미래 일정을 씀


def test_rolling_origin_cv_holds_covid(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[3]]
    cands = [nt.Candidate("SX", (1, 0, 0), (0, 1, 1, 12), use_exog=True, exog_cols=("workdays", "covid"))]
    other = _flip_future_covid(fake_dfm, "2020-08-01")
    a, _ = nt.rolling_origin_cv(y, cands, fake_dfm, origins=("2020-08-31",))
    b, _ = nt.rolling_origin_cv(y, cands, other, origins=("2020-08-31",))
    pd.testing.assert_frame_equal(a, b)


# --- 후보별 정상성 검증 (12/18 팀 기준: 모든 후보가 거친다) ----------------------------
def _ar1(n=120, phi=0.5, seed=1):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return pd.Series(x, index=pd.date_range("2014-01-01", periods=n, freq="MS"))


def test_adf_kpss_separates_stationary_and_random_walk():
    assert nt.adf_kpss(_ar1())["정상"]
    rw = _ar1(phi=1.0)
    assert not nt.adf_kpss(rw)["정상"]
    with pytest.raises(ValueError):
        nt.adf_kpss(pd.Series([1.0] * 30))


def test_sarimax_diagnostics_flags_unit_root():
    ok = nt.Candidate("AR1", (1, 0, 0), trend="c")
    res, _ = nt.fit_sarimax(_ar1() + 10, ok)
    d = nt.sarimax_diagnostics(res, ok, _ar1() + 10)
    assert d["정상성 통과"] and d["AR 최소근"] > 1 and {"LB12 p", "LB24 p"} <= set(d)
    rw = _ar1(phi=1.0)
    res2, _ = nt.fit_sarimax(rw, ok)
    assert not nt.sarimax_diagnostics(res2, ok, rw)["정상성 통과"]          # d=0 인데 단위근
    d1 = nt.Candidate("ARI", (1, 1, 0))
    res3, _ = nt.fit_sarimax(rw, d1)
    assert nt.sarimax_diagnostics(res3, d1, rw)["정상성 통과"]              # 차분하면 통과


def test_compare_candidates_reports_stationarity(fake_dfm):
    y = fake_dfm[nt.TARGET_COLS[0]]
    z = nt.to_model_scale(y, True)
    (ytr, yva, _), (ztr, zva, _) = nt.split(y), nt.split(z)
    tab, _ = nt.compare_candidates(ztr, zva, ytr, yva, [nt.Candidate("S", (1, 0, 0), (0, 1, 1, 12))])
    assert {"입력 ADF p", "입력 KPSS p", "AR 최소근", "정상성 통과"} <= set(tab.columns)


def test_pick_stationary():
    tab = pd.DataFrame({"MASE": [0.5, 0.7, 0.9], "정상성 통과": [False, True, True]}, index=["a", "b", "c"])
    assert nt.pick_stationary(tab) == "b"
    assert nt.pick_stationary(tab, exclude=["b"]) == "c"
    with pytest.raises(ValueError):
        nt.pick_stationary(tab.assign(**{"정상성 통과": False}))


def test_no_ar_terms_do_not_fail_root_check():
    """AR 항이 없는 모형(airline 등)은 AR 최소근 NaN, 근 조건 자동 통과. 불통과는 입력 검정 때문만."""
    ma = nt.Candidate("MA1", (0, 0, 1), trend="c")
    z = _ar1(phi=0.0) + 5
    res, _ = nt.fit_sarimax(z, ma)
    d = nt.sarimax_diagnostics(res, ma, z)
    assert d["AR 항 수"] == 0 and np.isnan(d["AR 최소근"])
    assert d["정상성 통과"] == (d["입력 ADF p"] < 0.05 and d["입력 KPSS p"] >= 0.05)
    assert d["입력 판정"].startswith("정상")
