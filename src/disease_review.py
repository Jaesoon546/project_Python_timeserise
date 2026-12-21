"""질환별 후보 재구성. 원점 이후 진료건수는 채점 단계에서만 사용한다."""

import os
import warnings
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import nhis_ts as nt
import nhis_disease as nd
import nhis_eye as eye

SEASON = 12
BASE = "전년동월"
REF = "12번 고정"
ORIGINS = (56, 68, 80)
# 보조 테스트 원점: 사양을 고정한 채 104개월 이후 6개월마다 재적합해 남은 기간을 예측한다.
TEST_ORIGINS = (104, 110, 116, 122)
CAL = ["n_days", "n_clinic_days", "covid_days"]
OWNERS = {
    "감기": "감기담당",
    "피부염": "피부염담당",
    "천식": "천식담당",
    "눈병": "눈병담당",
}
ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)
# 같은 사양을 Powell로 다시 적합했을 때 허용하는 로그우도 차이. 실행 환경마다
# 최적점이 달라지는 사양(우도가 평평하거나 MA 근이 경계에 붙은 경우)을 걸러낸다.
LLF_TOL = 0.05


@dataclass
class Model:
    name: str
    order: tuple = (0, 1, 1)
    season: tuple = (0, 0, 0, 12)
    design: str = "quarter"
    k: int = 0
    kind: str = "SARIMAX"


def specs(d):
    """첫 후보는 12번 표 16-2와 대조할 사양. 나머지는 담당자별 실험에서 선정."""
    groups = {
        "감기": [
            Model(REF, (0, 1, 2), (1, 0, 0, 12)),
            Model("감기 Fourier K2", (0, 1, 2), (0, 0, 2, 12), "rate", 2),
            Model("ARIMAX Fourier", (1, 0, 0), design="rate", k=2),
            Model("방역열 제외", (0, 1, 3), (1, 0, 0, 12), "omit"),
            Model("음이항 K2", design="rate", k=2, kind="NB"),
        ],
        "피부염": [
            Model(REF, (2, 1, 1), k=3),
            Model("SARIMA 무외생", (1, 0, 0), (0, 1, 1, 12), "none"),
            Model("SARIMA MA", (0, 0, 1), (0, 1, 1, 12), "none"),
            Model("SARIMA 계절AR", (0, 0, 0), (1, 1, 1, 12), "none"),
            Model("SARIMAX Base 진료일+방역", (1, 0, 0), (0, 1, 1, 12), "days"),
            Model("음이항 분기", kind="NB"),
        ],
        "천식": [
            Model(REF, (0, 1, 3), (1, 0, 0, 12)),
            Model("G_S3_X2", ([3], 1, 0), (1, 1, 0, 12), "covid"),
            Model("G_S3 달력", ([3], 1, 0), (1, 1, 0, 12), "days"),
            Model("계절 AR 방역", (0, 1, 3), (1, 0, 0, 12), "covid"),
            Model("음이항 분기", kind="NB"),
        ],
        "눈병": [
            Model(REF, (2, 1, [1, 6]), (0, 1, 1, 12), "decay"),
            Model("Fourier K3", (1, 1, 0), k=3),
            Model("Fourier K1", (1, 1, 0), k=1),
            Model("Fourier K2", (1, 1, 0), k=2),
            Model("분기 더미", (1, 1, 0)),
            Model("로그 ARIMA", (1, 1, 0), design="none"),
            Model("로그 SARIMA", (0, 1, 1), (0, 1, 1, 12), "none"),
            Model("음이항 분기", kind="NB"),
            Model("음이항 K3", k=3, kind="NB"),
        ],
    }
    return groups[d] + [Model(BASE, kind="naive"), Model("감쇠 HWES", kind="HW")]


def load(csv=None):
    df = nd.load_daily(csv or os.getenv("NHIS_CSV"))
    daily = nt.prepare(df)
    if (
        not daily.is_holiday.isin([0, 1]).all()
        or not np.isfinite(daily[nt.TARGET_COLS]).all().all()
    ):
        raise ValueError("공휴일 또는 진료건수 오류")
    m = nt.to_monthly(daily)
    if not m.index.equals(pd.date_range("2014-01", periods=128, freq="MS")):
        raise ValueError("월 인덱스 불일치")
    return m


def seasonal_naive_forecast(y_history, future_index):
    """피부염담당 08_Final_Evaluation의 고정 원점 계절 기준."""
    pred = np.tile(
        y_history.iloc[-SEASON:].to_numpy(), int(np.ceil(len(future_index) / SEASON))
    )[: len(future_index)]
    return pd.Series(pred, index=future_index)


def make_fourier(index, K, period=12):
    """눈병담당 Fourier SARIMAX의 달력 위상. 학습과 미래를 한 번에 생성."""
    t = index.year * 12 + index.month - 1
    fourier = pd.DataFrame(index=index)
    for k in range(1, K + 1):
        fourier[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        fourier[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    return fourier


def features(s, cal, n, c):
    end = cal.index[n - 1]
    if s.design == "none":
        return pd.DataFrame(index=cal.index)
    if s.design == "decay":
        return eye.design(cal, c, end, "초기 감쇠")
    if s.name == REF:
        return nd.design(cal, c, end, s.k)
    x = nt.make_exog_monthly(
        cal, use_quarter=s.design in ("quarter", "omit") and not s.k
    )
    if s.design == "rate":
        # 감기담당 7장. 방역일 비율에 원점 유지 적용
        x["covid"] = cal.covid_days / cal.n_days
    if s.k:
        x = pd.concat([x, make_fourier(cal.index, s.k)], axis=1)
    if s.design == "covid":
        x = x[["covid"]]
    x = nt.policy_exog(x, end, "omit" if s.design == "omit" else "hold")
    return x.loc[:, x.iloc[:n].nunique() > 1]


def optimizer_gap(r):
    """L-BFGS 해를 Powell로 다시 구해 로그우도가 같은 최적점인지 확인한다."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alt = r.model.fit(method="powell", maxiter=2000, disp=False)
    gap = abs(float(alt.llf) - float(r.llf))
    if not alt.mle_retvals.get("converged", False) or not np.isfinite(gap) or gap > LLF_TOL:
        raise ValueError(f"최적화 불안정 · L-BFGS와 Powell 로그우도 차이 {gap:.3f} > {LLF_TOL}")
    return gap


def fit(s, y, cal, horizon=24):
    n = len(y)
    idx = cal.index[n:]
    if (
        n not in (*ORIGINS, *TEST_ORIGINS)
        or len(idx) != horizon
        or (n < 104 and horizon != 24)
        or not 1 <= horizon <= 24
        or not y.index.equals(cal.index[:n])
        or not cal.index.equals(pd.date_range("2014-01", periods=n + horizon, freq="MS"))
    ):
        raise ValueError("원점·예측월 오류")
    if s.kind == "naive":
        return seasonal_naive_forecast(y, idx), {}, None
    if s.kind == "HW":
        r = ExponentialSmoothing(
            np.log1p(y),
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=12,
        ).fit()
        if not r.mle_retvals.success:
            raise ValueError("HWES 미수렴")
        return np.expm1(r.forecast(horizon)), {}, None
    c = nt.Candidate(s.name, s.order, s.season, True)
    x = features(s, cal, n, c)
    a, b = x.iloc[:n], x.iloc[n:]
    if s.kind == "NB":
        r, ok = nt.fit_negbin(y, a)
        if not ok:
            raise ValueError("음이항 미수렴")
        return nt.predict_negbin(r, idx, b), nt.negbin_diagnostics(r), None
    c.use_exog = bool(x.shape[1])
    gap = np.nan
    if c.use_exog:
        try:
            r, log = nd.fit(y, a, c)
            gap = optimizer_gap(r)
        except ValueError as error:
            if s.name == REF or "수렴·계수" not in str(error):
                raise
            # 원본 최적화 실패를 기록한다. 차수나 검정 기준은 변경하지 않는다.
            with warnings.catch_warnings(record=True) as retries:
                r = SARIMAX(
                    np.log1p(y), exog=a, order=s.order, seasonal_order=s.season
                ).fit(method="powell", maxiter=500, disp=False)
            log = "1차 미수렴, Powell 재시도 " + " | ".join(
                str(x.message) for x in retries
            )
            if not r.mle_retvals["converged"] or not np.isfinite(r.params).all():
                raise ValueError("Powell 재시도 미수렴")
    else:
        r = SARIMAX(np.log1p(y), order=s.order, seasonal_order=s.season).fit(
            disp=False, maxiter=200
        )
        log = ""
        if not r.mle_retvals["converged"] or not np.isfinite(r.params).all():
            raise ValueError("미수렴 또는 계수 오류")
        gap = optimizer_gap(r)
    info = nd.diagnostics(r, y, a, c)
    info.update(경고=log, 외생=",".join(x.columns), 최적화차이=gap)
    if not all(
        np.isfinite(v) and v > 1.000001 for v in np.abs(np.r_[r.arroots, r.maroots])
    ):
        raise ValueError("AR 또는 MA 근 경계")
    f = nd.forecast(r, b)
    if not f.index.equals(idx) or not ((f.lower <= f.pred) & (f.pred <= f.upper)).all():
        raise ValueError("예측구간 또는 예측 날짜 오류")
    return f.pred, info, (r, f)


def score(y, actual, pred):
    """실제값 일부만 채점되거나 연차별 분모가 달라지는 것을 차단한다."""
    if len(actual) not in (12, 24) or len(y) not in (*ORIGINS, 104):
        raise ValueError("학습·평가 길이 오류")
    months = pd.date_range("2014-01", periods=len(y) + 24, freq="MS")
    offset = len(y)
    valid = (
        [months[offset:]]
        if len(actual) == 24
        else [months[offset : offset + 12], months[offset + 12 :]]
    )
    if not y.index.equals(months[:offset]) or not any(
        actual.index.equals(i) for i in valid
    ):
        raise ValueError("학습·평가 월 불일치")
    if any(
        v.isna().any() or not np.isfinite(v).all() or (v < 0).any()
        for v in (y, actual, pred)
    ):
        raise ValueError("결측·무한대·음수는 채점 불가")
    if not pred.index.equals(actual.index) or actual.sum() <= 0:
        raise ValueError("예측 날짜·수치 오류")
    row = nt.metrics(actual, pred, y)
    row["분모"] = y.diff(12).abs().mean()
    row["평균편향"] = (pred - actual).mean()
    return row


def reason(info):
    for field in ("입력 ADF p", "입력 KPSS p", "LB12 p", "LB24 p", "JB p"):
        if not 0 <= info[field] <= 1:
            raise ValueError(f"{field} 검정값 오류")
    return ", ".join(
        key
        for key, ok in [
            ("ADF", info["입력 ADF p"] < 0.05),
            ("KPSS", info["입력 KPSS p"] >= 0.05),
            *[(p, info[p + " p"] >= 0.05) for p in ["LB12", "LB24", "JB"]],
        ]
        if not ok
    ) or ("충족" if info["종합 통과"] else "종합 진단 미충족")


def compare(d, m):
    """검증 전용. 104개월 이후 입력은 받지 않는다."""
    if len(m) != 104:
        raise ValueError("검증에는 104개월만 전달")
    rows = []
    for s in specs(d):
        for n in ORIGINS:
            y = m[d + "진료건수"].astype(float)
            row = dict(모형=s.name, 학습=n, 원점=f"{y.index[n-1]:%Y-%m}", 계열=s.kind)
            try:
                with warnings.catch_warnings(record=True) as logs:
                    p, info, _ = fit(s, y.iloc[:n], m[CAL].iloc[: n + 24])
                    row.update(info)
                    row.update(score(y[:n], y.iloc[n : n + 24], p))
                    row["판정"] = reason(info) if s.kind == "SARIMAX" else "비교용"
                    if logs:
                        row["추가경고"] = " | ".join(set(str(w.message) for w in logs))
            except ERRORS as ex:
                row.update(판정="실패", 오류=str(ex), MASE=np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def rank(cv):
    tab = cv.pivot(index="모형", columns="학습", values="MASE").reindex(columns=ORIGINS)
    tab = tab.where(np.isfinite(tab) & (tab >= 0))
    tab["평균"] = tab.mean(axis=1, skipna=False)
    tab["80개월 진단"] = cv[cv.학습 == 80].set_index("모형")["판정"]
    tab["적격"] = tab["평균"].notna() & tab["80개월 진단"].eq("충족")
    return tab.sort_values("평균", kind="stable")


def sensitivity(r):
    """천식담당 09의 A~D 비교. A 외의 결과는 선택에 사용하지 않는다."""
    burn = max(int(r.loglikelihood_burn), int(r.filter_results.nobs_diffuse))
    rows = []
    for label, values, skip in [
        ("A 일반", r.resid, 13),
        ("B 일반", r.resid, burn),
        ("C 표준화", r.filter_results.standardized_forecasts_error[0], 13),
        ("D 표준화", r.filter_results.standardized_forecasts_error[0], burn),
    ]:
        z = np.asarray(values)[skip:]
        a, b = acorr_ljungbox(z, lags=[12, 24], model_df=nt._arma_df(r))["lb_pvalue"]
        rows.append(
            dict(
                방법=label,
                제외=skip,
                n=len(z),
                LB12=a,
                LB24=b,
                JB=jarque_bera(z).pvalue,
                ARCH12=het_arch(z, nlags=12)[1],
            )
        )
    return pd.DataFrame(rows)


def freeze(d, dev, calendar, cv):
    """104개월 진단은 잠금 전 개발자료 선별. 기존 테스트 실제값은 받지 않는다."""
    if len(dev) != 104 or len(calendar) != 128 or list(calendar.columns) != CAL:
        raise ValueError("최종 적합은 목표값 104개월과 달력 128개월만 허용")
    tab = rank(cv)
    rows = []
    fitted = {}
    for s in specs(d):
        if s.kind not in ("SARIMAX", "naive"):
            continue
        try:
            p, info, obj = fit(s, dev, calendar)
            if s.kind == "SARIMAX":
                rows.append(dict(모형=s.name, 판정=reason(info), **info))
            fitted[s.name] = (p, obj)
        except ERRORS as e:
            rows.append(dict(모형=s.name, 판정="실패", 오류=str(e)))
    diag = pd.DataFrame(rows).set_index("모형")
    tab["104개월 진단"] = diag.판정
    tab["최종적격"] = tab.적격 & tab["104개월 진단"].eq("충족")
    eligible = tab.index[tab.최종적격]
    winner = eligible[0] if len(eligible) else None
    return tab, diag, fitted, winner


def rolling_test(d, y, calendar, winner):
    """보조 테스트. 선정 사양을 바꾸지 않고 104·110·116·122개월에서 재적합해 남은 달을 예측한다.

    104개월 행은 본 테스트(24개월)와 같다. 이후 원점은 예측 기간이 18·12·6개월로 짧아지며
    MASE 분모는 각 원점 이전 자료의 전년 동월 절대차 평균이다. 평균은 원점 간 단순 평균이다.
    """
    if len(y) != 128 or len(calendar) != 128 or list(calendar.columns) != CAL:
        raise ValueError("보조 테스트에는 128개월 목표값과 달력이 필요")
    names = [name for name in dict.fromkeys([BASE, REF, winner]) if name]
    lookup = {s.name: s for s in specs(d)}
    rows = []
    for n in TEST_ORIGINS:
        h = len(y) - n
        actual = y.iloc[n:]
        for name in names:
            row = dict(질환=d, 모형=name, 학습=n, 원점=f"{y.index[n - 1]:%Y-%m}", 예측개월=h)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p, _, _ = fit(lookup[name], y.iloc[:n], calendar.iloc[: n + h], horizon=h)
                p = pd.Series(np.asarray(p, dtype=float), index=actual.index)
                if not np.isfinite(p).all() or (p < 0).any():
                    raise ValueError("예측값 오류")
                row.update(nt.metrics(actual, p, y.iloc[:n]))
            except ERRORS as ex:
                row.update(MASE=np.nan, 오류=str(ex))
            rows.append(row)
    table = pd.DataFrame(rows)
    pivot = table.pivot(index="모형", columns="원점", values="MASE")
    if BASE in pivot.index:
        better = pivot.lt(pivot.loc[BASE]).where(pivot.notna())
        table["전년동월보다 작음"] = [
            bool(better.at[r.모형, r.원점]) if pd.notna(better.at[r.모형, r.원점]) else None
            for r in table.itertuples()
        ]
    return table


def evaluate(d, y, fitted, winner):
    """테스트 채점만 수행. 최종 후보와 고정 기준이 같으면 한 번만 계산한다."""
    rows = []
    paths = pd.DataFrame({"실제": y.iloc[104:]})
    for name in dict.fromkeys([BASE, REF, winner]):
        if name is None or name not in fitted:
            continue
        p, obj = fitted[name]
        paths[name] = p
        for period, sl in [
            ("전체", slice(None)),
            ("1년차", slice(12)),
            ("2년차", slice(12, None)),
        ]:
            actual = y.iloc[104:].iloc[sl]
            row = score(y.iloc[:104], actual, p.iloc[sl])
            if obj:
                f = obj[1].iloc[sl]
                row["95%포함률"] = 100 * actual.between(f.lower, f.upper).mean()
            rows.append(dict(질환=d, 모형=name, 기간=period, **row))
    if winner:
        f = fitted[winner][1][1]
        paths["하한"] = f.lower
        paths["상한"] = f.upper
    return pd.DataFrame(rows), paths


def bridge(d, cv, metrics, winner, reference):
    """12번 원본 결과와 검증·테스트 시점을 따로 대조한다."""
    required = {"질환", "기간", "모형", "원점", "MASE"}
    if not required.issubset(reference.columns):
        raise ValueError("12번 scores.csv 필수 열 누락")
    ref = reference[(reference.질환 == d) & (reference.기간 == "전체")].pivot(
        index="원점", columns="모형", values="MASE"
    )
    anchors = ["2018-08", "2019-08", "2020-08", "2022-08"]
    required_models = ["전년동월", "질환별 고정", "ARX", "VARX"]
    if not set(required_models).issubset(ref.columns) or not set(anchors).issubset(
        ref.index
    ):
        raise ValueError("12번 기준 모형 또는 원점 누락")
    ref = ref.loc[anchors, required_models].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(ref.to_numpy()).all() or (ref < 0).any().any():
        raise ValueError("12번 MASE 오류")
    for name, key in [(BASE, "전년동월"), (REF, "질환별 고정"), (winner, "수정 후보")]:
        if name is None:
            continue
        row = cv[cv.모형 == name].set_index("원점")["MASE"].copy()
        last = metrics[(metrics.기간 == "전체") & (metrics.모형 == name)]
        row.loc["2022-08"] = np.nan if last.empty else last.MASE.iloc[0]
        ref[key + " 재계산"] = row
        if key != "수정 후보":
            ref[key + " 차이"] = row - ref[key]
    delta = ref[["전년동월 차이", "질환별 고정 차이"]]
    ref["재현 확인"] = np.where(
        delta.isna().any(axis=1),
        "비교 불가",
        np.where(delta.abs().max(axis=1) <= 1e-6, "일치", "차이 확인 필요"),
    )
    return ref


def optional_bridge(d, cv, metrics, winner, path):
    """선택적 대조 실패는 본 분석 결과와 분리한다."""
    if not path:
        return None, "미지정"
    try:
        result = bridge(d, cv, metrics, winner, pd.read_csv(path))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return (
            None,
            f"대조 실패 ({type(exc).__name__}) · 파일과 필수 열, 모형 및 원점 확인",
        )
    return result, (
        "일치" if result["재현 확인"].eq("일치").all() else "원점별 결과 확인"
    )


def withheld(d, tab, metrics):
    """적격 후보가 없을 때도 기준 성능과 탈락 사유를 남긴다. 후보를 대신 채택하지 않는다."""
    row = dict(질환=d, 담당=OWNERS[d], 상태="적격 없음 · 채택 보류")
    if tab is None or metrics is None or metrics.empty:
        return row
    q = metrics.pivot(index="모형", columns="기간", values="MASE")
    if BASE in q.index:
        row.update(
            전년동월=q.at[BASE, "전체"],
            기준첫해=q.at[BASE, "1년차"],
            기준둘째해=q.at[BASE, "2년차"],
        )
    if REF in q.index:
        row["고정모형_MASE"] = q.at[REF, "전체"]
    arima = tab[~tab["80개월 진단"].isin(["비교용"])]
    ranked = arima[arima.평균.notna()]
    if len(ranked):
        top = ranked.index[0]
        row.update(
            검증1순위_미적격=top,
            검증평균=ranked.at[top, "평균"],
            기준검증=tab.at[BASE, "평균"] if BASE in tab.index else np.nan,
        )
    row["탈락사유"] = " | ".join(
        f"{name}: 80개월 {r['80개월 진단']}, 104개월 {r['104개월 진단']}"
        + ("" if pd.notna(r.평균) else ", 원점 실패")
        for name, r in arima.iterrows()
    )
    return row


def assess(d, tab, diag, metrics, w):
    if not w:
        return withheld(d, tab, metrics)
    q = metrics.pivot(index="모형", columns="기간", values="MASE")
    candidate = next(spec for spec in specs(d) if spec.name == w)
    base = q.at[BASE, "전체"]
    change = 100 * (1 - q.at[w, "전체"] / base) if base > 0 else np.nan
    fixed = q.at[REF, "전체"] if REF in q.index else np.nan
    return dict(
        질환=d,
        담당=OWNERS[d],
        후보=w,
        차수=str(candidate.order),
        계절차수=str(candidate.season),
        외생열=diag.at[w, "외생"] or "없음",
        고정모형_MASE=fixed,
        고정대비차이=q.at[w, "전체"] - fixed,
        기준첫해=q.at[BASE, "1년차"],
        기준둘째해=q.at[BASE, "2년차"],
        검증평균=tab.at[w, "평균"],
        기준검증=tab.at[BASE, "평균"],
        테스트=q.at[w, "전체"],
        전년동월=q.at[BASE, "전체"],
        개선율_pct=change,
        첫해=q.at[w, "1년차"],
        둘째해=q.at[w, "2년차"],
        상태=(
            "모형 채택 · 전년동월 대비 오차 감소"
            if change > 0
            else "모형 채택 · 전년동월 대비 오차 감소 없음"
        ),
        **diag.loc[
            w, ["입력 ADF p", "입력 KPSS p", "LB12 p", "LB24 p", "JB p"]
        ].to_dict(),
    )
