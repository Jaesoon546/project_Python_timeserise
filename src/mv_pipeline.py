"""월별 4질환 통합 비교. 예측 함수는 원점 이후 진료건수를 받지 않는다."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.api import VAR

import nhis_ts as nt
import nhis_mv as mv

ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError, mv.VarmaxFitError)


@dataclass(frozen=True)
class Spec:
    family: str
    transform: str = "level"
    p: int = 0  # VAR 계열에서 0은 원점별 BIC
    k: int = 0
    decay: bool = False
    q: int = 0
    trend: bool = False

    @property
    def state(self):
        return self.family in ("VARMA", "VARMAX")

    @property
    def es(self):
        return self.family in ("HWES", "SES")


def candidates(run_varma=True):
    specs = {
        "VAR D12 BIC": Spec("VAR", "D12"),
        "VAR 수준 BIC": Spec("VAR"),
        "VAR 1차 BIC": Spec("VAR", "d1"),
        "VAR 혼합차분 BIC": Spec("VAR", "mixed"),
        "VARX D12 BIC": Spec("VARX", "D12"),
        "VARX 혼합차분 BIC": Spec("VARX", "mixed"),
        "SES": Spec("SES"),
        "HWES 감쇠추세 + 계절12": Spec("HWES", trend=True),
        "HWES 계절12 (추세 없음)": Spec("HWES"),
    }
    for p in (0, 1, 2):
        specs[f"VARX 수준 {p or 'BIC'}"] = Spec("VARX", p=p)
    for k in range(5):
        for decay in (False, True):
            specs[f"VARX 1차 K{k} BIC" + (" 감쇠" if decay else "")] = Spec("VARX", "d1", k=k, decay=decay)
    if run_varma:
        for q in (0, 1):
            specs[f"VARMA(1,{q}) D12"] = Spec("VARMA", "D12", 1, q=q)
            specs[f"VARMAX(1,{q}) 수준"] = Spec("VARMAX", "level", 1, q=q)
    return specs


def design(months, origin, spec, policy):
    if spec.family not in ("VARX", "VARMAX"):
        return None
    x = nt.make_exog_monthly(months, use_quarter=spec.transform not in ("mixed", "D12"),
                             fourier_k=spec.k)
    x = nt.policy_exog(x, origin, policy)
    if spec.decay and "covid" in x:
        # 원점에 관측된 첫 전환만 사용한다. 반감기 3개월은 탐색 가정이다.
        starts = x.loc[:origin, "covid"].diff().eq(1)
        if starts.any():
            t = np.arange(len(x)) - x.index.get_loc(starts.idxmax())
            x["decay"] = np.where(t >= 0, np.exp2(-t/3), 0.)
    if spec.transform == "d1":
        x = x.diff()
    return x.loc[:, x.loc[:origin].nunique() > 1]


def transform(z, kind):
    if kind != "mixed":
        return mv.transform(z, kind).dropna()
    w = z.diff(12)
    for c in nt.TARGET_COLS[:3]:
        w[c] = w[c].diff()
    return w.dropna()


def restore(path, z, kind):
    if kind != "mixed":
        return mv._invert(path, z.to_numpy(), kind)
    w = np.array(path, dtype=float, copy=True)
    w[:, :3] = w[:, :3].cumsum(axis=0) + z.diff(12).iloc[-1, :3].to_numpy()
    return mv._invert(w, z.to_numpy(), "D12")


def var_se(res, kind, h):
    """역차분한 MA 계수로 누적 예측오차 분산 계산. 모수·달력은 고정한다."""
    a = res.ma_rep(h-1).copy()
    if kind == "d1":
        a = a.cumsum(axis=0)
    if kind == "mixed":
        a[:, :3] = a[:, :3].cumsum(axis=0)
    if kind in ("D12", "mixed"):
        for j in range(12, h):
            a[j] += a[j-12]
    cov = (a @ np.asarray(res.sigma_u) @ a.transpose(0, 2, 1)).cumsum(axis=0)
    return np.sqrt(np.maximum(np.diagonal(cov, axis1=1, axis2=2), 0))


def inputs(train, months, spec, policy):
    if list(train.columns) != list(nt.TARGET_COLS) or not train.index.equals(months.index[:len(train)]):
        raise ValueError("학습 자료의 열 또는 원점 확인")
    if len(months)-len(train) not in (0,24) or not months.index.equals(pd.date_range('2014-01', periods=len(months), freq='MS')):
        raise ValueError("원점 직후 24개월 연속 달력 필요")
    z = np.log1p(train)
    w = transform(z, spec.transform)
    x = design(months, train.index[-1], spec, policy)
    if x is not None:
        x = x.loc[:, x.loc[w.index].nunique() > 1]
    return z, w, x


def forecast(train, months, spec, policy="hold", maxlags=6, reuse=None):
    z, w, x = inputs(train, months, spec, policy)
    ev = months.index[len(train):]
    xt = x.loc[w.index] if x is not None else None
    xf = x.loc[ev] if x is not None else None
    info = {"외생변수": ", ".join(x.columns) if x is not None else "-", "수렴": True}
    se = np.full((24, 4), np.nan)
    if spec.es:
        res = {c: mv.fit_es(z[c], spec.family, seasonal_periods=12, trend=spec.trend) for c in z}
        if not all(r.mle_retvals.success for r in res.values()):
            raise ValueError("지수평활 미수렴")
        mean = np.column_stack([r.forecast(24) for r in res.values()])
    else:
        if spec.state:
            st = mv.input_stationarity(w, xt)
            if not st["정상"].all():
                raise ValueError(f"입력 정상 {int(st['정상'].sum())}/4 · MLE 생략")
            scale = mv.Standardizer(w)
            if reuse is None:
                res, ok, method = mv.fit_varmax(scale.fwd(w), (spec.p, spec.q), xt)
                if not ok:
                    raise ValueError("상태공간 미수렴")
                info["최적화"] = method
            else:
                res = reuse
            if spec.q:
                radius = max(abs(np.linalg.eigvals(res.coefficient_matrices_vma[0])))
                if not np.isfinite(radius) or radius >= 1:
                    raise ValueError("MA 가역성 미충족")
            if len(ev):
                fc = res.get_forecast(steps=24, exog=xf)
                path = scale.inv(fc.predicted_mean).to_numpy()
                # 계절 역차분에서 2년차 공분산이 빠지는 구간은 제공하지 않는다.
                count = 24 if spec.transform == "level" else 12
                se[:count] = np.asarray(fc.se_mean)[:count] * scale.sd.to_numpy()
            p = spec.p
        else:
            p = spec.p or max(1, int(VAR(w, exog=xt).select_order(maxlags).bic))
            res = mv.fit_var(w, p, xt)
            if len(ev):
                path = res.forecast(w.iloc[-p:].to_numpy(), 24, exog_future=None if xf is None else xf.to_numpy())
            se = var_se(res, spec.transform, 24)
            info["보정 포트맨토 p"] = res.test_whiteness(12, adjusted=True).pvalue
            info["다변량 정규성 p"] = res.test_normality().pvalue
        info["lag"] = p
        info.update(mv.multivariate_diagnostics(res, w, xt))
        info["정상성 통과"] = bool(info["정상성 통과"] and
                               np.isfinite(info["AR 최소근"]) and info["AR 최소근"] > 1.000001)
        if len(ev):
            mean = restore(path, z, spec.transform)
    if not len(ev):
        return dict(info=info, res=res)
    def back(v):
        return pd.DataFrame(np.expm1(v), columns=train.columns, index=ev)
    pred = back(mean)
    if not np.isfinite(pred.to_numpy()).all() or (pred < 0).any().any():
        raise ValueError("비유한 또는 음수 예측")
    width = norm.ppf(.975) * se
    return dict(pred=pred, lower=back(mean-width), upper=back(mean+width), info=info, res=res)


def allowed(spec, info):
    return bool(info.get("수렴", False) and (spec.es or info.get("정상성 통과", False) == True))


def select(table):
    pool = table.loc[table["적격"].eq(True)].sort_values(["검증 평균 MASE", "롤링원점 평균 MASE"])
    return {family: group.index[0] for family, group in pool.groupby("계열")}


def evaluate(months, specs, maxlags=6, policy="hold", progress=print):
    """104개월만 허용. 104개월 재적합에는 미래 달력과 관측값 모두 사용하지 않는다."""
    if not months.index.equals(pd.date_range("2014-01", periods=104, freq="MS")):
        raise ValueError("검증은 2014-01~2022-08만 허용")
    if policy not in ("hold", "omit"):
        raise ValueError("actual은 사후 비교 전용")
    y = months[nt.TARGET_COLS].astype(float)
    cv, audit, fits, rows, scenarios, inputs_by_model = [], [], {}, [], [], []
    base = "기준: 전년 같은 달 반복"
    for n in (56, 68, 80):
        tr, ev = y.iloc[:n], y.iloc[n:n+24]
        pred = pd.DataFrame({c: nt.seasonal_naive_origin(tr, ev.index) for c in tr})
        cv.append(mv.metrics_table(ev, pred, tr, base, m=12).assign(원점=f"{tr.index[-1]:%Y-%m}"))
    for name, spec in specs.items():
        progress(name)
        scores, reasons, valid = {}, [], None
        row = {"모형": name, "계열": spec.family}
        for n in (80, 56, 68, 104):
            tr, ev = y.iloc[:n], y.iloc[n:n+24]
            origin = tr.index[-1]
            item = {"모형": name, "원점": f"{origin:%Y-%m}", "학습개월": n, "오류": ""}
            audit.append(item)
            try:
                if n in (80, 104) and not spec.es:
                    _, w, x = inputs(tr, months.iloc[:n], spec, policy)
                    st = mv.input_stationarity(w, x)
                    inputs_by_model.append(st.rename_axis("질환").reset_index().assign(모형=name, 학습개월=n))
                    row[f"{n}개월 정상 계열"] = int(st["정상"].sum())
                    if spec.state and not st["정상"].all():
                        raise ValueError("입력 정상성 미충족으로 MLE 생략")
                result = forecast(tr, months.iloc[:n+24], spec, policy, maxlags)
                info = result["info"]
                item.update(info)
                if n in (80, 104):
                    row[f"{n}개월 lag"] = info.get("lag")
                    if not allowed(spec, info):
                        reasons.append(f"{n}개월 정상성·근 또는 수렴 미충족")
                if n == 104:
                    continue
                metrics = mv.metrics_table(ev, result["pred"], tr, name, m=12)
                if not np.isfinite(metrics.MASE).all():
                    raise ValueError("MASE 확인")
                scores[n] = metrics.MASE.mean()
                cv.append(metrics.assign(원점=item["원점"], lag=info.get("lag", np.nan)))
                if n == 80:
                    valid = result
            except ERRORS as exc:
                item["오류"] = str(exc)
                reasons.append(f"{n}개월 {exc}")
                if n == 80 and spec.state:
                    break
        row.update({"적격": not reasons and len(scores) == 3, "제외 사유": " / ".join(reasons),
                    "검증 평균 MASE": scores.get(80, np.nan),
                    "롤링원점 평균 MASE": np.mean(list(scores.values())) if len(scores) == 3 else np.nan})
        rows.append(row)
        if row["적격"]:
            fits[name] = valid
        if spec.family not in ("VARX", "VARMAX"):
            continue
        for which in ("hold", "actual", "omit"):
            rec = dict(policy=which, family=spec.family, candidate=name, MASE=np.nan, error="")
            scenarios.append(rec)
            try:
                if spec.state and valid is None:
                    raise ValueError("검증 적합 제외")
                alt = valid if which == policy else forecast(
                    y.iloc[:80], months, spec, which, maxlags,
                    reuse=valid["res"] if valid and which == "actual" and policy == "hold" else None)
                if alt is None:
                    raise ValueError("검증 적합 실패")
                rec["lag"] = alt["info"]["lag"]
                rec["학습 적격"] = allowed(spec, alt["info"])
                rec["MASE"] = mv.metrics_table(y.iloc[80:], alt["pred"], y.iloc[:80], name, m=12).MASE.mean()
            except ERRORS as exc:
                rec["error"] = str(exc)
    table = pd.DataFrame(rows).set_index("모형")
    scen = pd.DataFrame(scenarios)
    if not scen.empty:
        scen["best"] = scen.MASE.eq(scen.groupby(["policy", "family"]).MASE.transform("min"))
        scen["최종선정"] = scen.policy.eq(policy) & scen.candidate.isin(select(table).values())
    return (table, pd.DataFrame(audit), pd.concat(cv), scen, fits,
            pd.concat(inputs_by_model, ignore_index=True) if inputs_by_model else pd.DataFrame())
