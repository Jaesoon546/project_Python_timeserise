"""눈병 7-4~7-8. 기존 선정 모형의 차수는 고정하고 개입 효과를 비교한다."""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.structural import UnobservedComponents

import nhis_disease as nd
import nhis_ts as nt

EFFECTS = ("기본", "초기 펄스", "초기 감쇠", "초기 램프")
UCM = ("고정 계절 UCM", "확률 계절 UCM")
WINDOWS = (48, 60, 72)
BASE = "전년 동월"
HW = "감쇠추세 HWES"
ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError)


def design(m, candidate, end, effect):
    """원점까지 관측한 전환만 사용한다. 초기 반감기 3개월, 램프 상한 6개월."""
    if effect not in (*EFFECTS, "해제 시나리오"):
        raise ValueError(effect)
    x = nd.design(m, candidate, end)
    if effect == "기본" or "covid" not in x:
        return x
    delta = x.loc[:end, "covid"].diff()
    events = delta.index[delta == (-1 if effect == "해제 시나리오" else 1)]
    if events.empty:
        return x
    t = np.arange(len(x)) - x.index.get_loc(events[0])
    if effect == "초기 펄스":
        x["pulse"] = (t == 0).astype(float)
    elif effect == "초기 감쇠":
        x["decay"] = np.where(t >= 0, np.exp2(-t / 3), 0.)
    elif effect == "초기 램프":
        x["ramp"] = np.clip(t + 1, 0, 6) / 6
    else:
        x["recovery"] = np.clip(t + 1, 0, 6) / 6
    return x


def structural(train, x, stochastic):
    res = UnobservedComponents(np.log1p(train), level="local level", seasonal=12,
                               stochastic_seasonal=stochastic, exog=x).fit(disp=False, maxiter=500)
    if not res.mle_retvals["converged"] or not np.isfinite(res.params).all():
        raise ValueError("UCM 수렴·계수 확인")
    p = nt.residual_tests(res, skip=13)["p"].to_numpy()
    return res, dict(zip(("LB12 p", "LB24 p", "JB p"), p))


def _hw(train, index):
    fit = ExponentialSmoothing(np.log1p(train), trend="add", damped_trend=True,
                               seasonal="add", seasonal_periods=12).fit()
    if not fit.mle_retvals.success:
        raise ValueError("HWES 미수렴")
    return pd.Series(np.expm1(np.asarray(fit.forecast(len(index)))), index=index)


def _origin(y, monthly, candidate, n):
    history, truth = y.iloc[:n], y.iloc[n:n+24]
    end = history.index[-1]
    m = monthly.iloc[:n+24]
    preds, rows = {}, []

    def evaluate(name, group, length=None):
        train = history if length is None else history.iloc[-length:]
        row = {"모형": name, "분류": group, "원점": end.strftime("%Y-%m"),
               "학습개월": len(train), "MASE": np.nan, "오류": "", "경고": ""}
        rows.append(row)
        if length and length > n:
            row.update({"오류": "학습기간 부족", "학습개월": 0})
            return
        try:
            with warnings.catch_warnings(record=True) as log:
                warnings.simplefilter("always")
                if group == "기준":
                    pred = nt.seasonal_naive_origin(y, truth.index)
                elif group == "HWES":
                    pred = _hw(train, truth.index)
                elif group == "결합":
                    parts = name.split(" + ")
                    if any(part not in preds for part in parts):
                        raise ValueError("구성 예측 누락")
                    pred = sum(preds[part] for part in parts) / len(parts)
                else:
                    effect = name if group == "개입" else "기본"
                    x = design(m.loc[train.index[0]:], candidate, end, effect)
                    xt = x.loc[train.index]
                    row["입력"] = ", ".join(x.columns)
                    if group == "UCM":
                        res, diag = structural(train, xt, name == UCM[1])
                        row.update(diag)
                    else:
                        res, row["경고"] = nd.fit(train, xt, candidate)
                        if n in (80, 104) and group == "개입":
                            row.update(nd.diagnostics(res, train, xt, candidate))
                    if truth.empty:
                        return
                    pred = nd.forecast(res, x.loc[truth.index]).pred
                if not pred.index.equals(truth.index) or not np.isfinite(pred).all() or (pred < 0).any():
                    raise ValueError("예측 날짜·수치 확인")
                # 창이 달라도 동일 원점에서는 공통 전체 이력으로 척도를 고정한다.
                scores = nt.metrics(truth, pred, history)
                if not np.isfinite(scores["MASE"]):
                    raise ValueError("MASE 계산 불가")
                row.update(scores)
                row["편향(예측-실제)"] = (pred-truth).mean()
                preds[name] = pred
        except ERRORS as exc:
            row["오류"] = f"{type(exc).__name__} {exc}"
        finally:
            row["경고"] = " | ".join(filter(None, [row["경고"], *dict.fromkeys(str(w.message) for w in log)]))

    for name in EFFECTS:
        evaluate(name, "개입")
    for name in UCM:
        evaluate(name, "UCM")
    if len(truth):
        evaluate(BASE, "기준")
        evaluate(HW, "HWES")
        for length in WINDOWS:
            evaluate(f"최근 {length}개월", "기간", length)
        for other in (BASE, UCM[0], HW, UCM[0]+" + "+HW):
            evaluate("기본 + "+other, "결합")
    return rows


def compare(y, monthly, candidate):
    dates = pd.date_range("2014-01", periods=104, freq="MS")
    if not y.index.equals(dates) or not monthly.index.equals(dates):
        raise ValueError("2014-01~2022-08만 허용")
    if not y.astype(float).equals(monthly[nt.disease_info("눈병")["col"]].astype(float)):
        raise ValueError("눈병 자료 확인")
    rows = [row for n in (56, 68, 80, 104) for row in _origin(y, monthly, candidate, n)]
    detail = pd.DataFrame(rows)
    summary = []
    for name, part in detail.groupby("모형", sort=False):
        g = part.set_index("원점")
        scores = g.MASE.reindex(["2018-08", "2019-08", "2020-08"])
        ok = (name in EFFECTS and scores.notna().all() and g["오류"].eq("").all()
              and "종합 통과" in g and g.loc[["2020-08", "2022-08"], "종합 통과"].eq(True).all())
        summary.append({"모형": name, "분류": g["분류"].iloc[0], "적격": bool(ok),
                        "원점 수": scores.count(), "검증 MASE": scores.iloc[-1],
                        "롤링 평균": scores.mean(skipna=False), **scores.to_dict()})
    return pd.DataFrame(summary).set_index("모형"), detail


def choose(table):
    valid = table.loc[table.index.isin(EFFECTS) & table["적격"]]
    if valid.empty:
        raise RuntimeError("개입 단계 적격 후보 없음. 테스트 보류")
    return valid.sort_values(["검증 MASE", "롤링 평균"]).index[0]


def recovery(monthly, train, candidate):
    """해제 후 4개월만 관측했다. 실제 테스트값은 받지 않고 별도 민감도만 표시한다."""
    if not train.index.equals(pd.date_range("2014-01", periods=104, freq="MS")):
        raise ValueError("2022-08 원점 전용")
    x = design(monthly, candidate, train.index[-1], "해제 시나리오")
    if "recovery" not in x:
        raise ValueError("관측된 해제 시점 없음")
    res, log = nd.fit(train, x.loc[train.index], candidate)
    return nd.forecast(res, x.iloc[len(train):]), log
