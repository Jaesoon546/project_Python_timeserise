"""네 질환의 고정 사양 예측 비교. 원점 이후에는 달력 변수만 전달한다."""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import jarque_bera
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.varmax import VARMAX

import nhis_ts as nt
import nhis_mv as mv
import mv_pipeline as pipe
import nhis_disease as nd
import nhis_eye as eye

COLS = list(nt.TARGET_COLS)
CALENDAR = ["n_days", "n_clinic_days", "covid_days"]
NAMES = [c.replace("진료건수", "") for c in COLS]
ORIGINS = (56, 68, 80, 104)
X_SPEC = pipe.Spec("VARX", "d1", p=1, k=4)
ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)


def prepare(train, calendar):
    if len(train) not in ORIGINS or list(calendar.columns) != CALENDAR:
        raise ValueError("공통 원점과 달력 열을 확인하세요.")
    if not np.isfinite(train).all().all() or (train < 0).any().any():
        raise ValueError("학습 결측·음수")
    z, w, x = pipe.inputs(train, calendar, X_SPEC, "hold")
    future = x.iloc[len(train):]
    if len(future) != 24:
        raise ValueError("미래 24개월 달력 필요")
    return z, w, x.loc[w.index], future


def state_fit(w, x, future, q):
    """동일 척도와 추정법으로 MA 유무 비교. 방법별 수렴 실패는 그대로 보고한다."""
    scaler = mv.Standardizer(w)
    center, spread = x.mean(), x.std()
    x, future = (x-center)/spread, (future-center)/spread
    with warnings.catch_warnings(record=True) as log:
        warnings.simplefilter("always")
        model = VARMAX(scaler.fwd(w), exog=x, order=(1, q), trend="c",
                       enforce_stationarity=True, enforce_invertibility=True)
        r = model.fit(method="lbfgs", maxiter=450, maxfun=60000, disp=False, cov_type="none")
        if not r.mle_retvals.get("converged") and np.isfinite(r.params).all():
            r = model.fit(start_params=r.params, method="powell", maxiter=200, disp=False, cov_type="none")
    it = r.mle_retvals.get("iterations")
    if not r.mle_retvals.get("converged") or not np.isfinite(r.params).all():
        raise ValueError(f"미수렴 또는 계수 이상 ({it}회)")
    radius = max(abs(np.linalg.eigvals(r.coefficient_matrices_var[0])))
    ma = max(abs(np.linalg.eigvals(r.coefficient_matrices_vma[0]))) if q else 0.
    if not (radius < 1 and ma < 1):
        raise ValueError("안정성·가역성 미충족")
    path = scaler.inv(r.forecast(steps=len(future), exog=future))
    return path, r.resid.iloc[1:], {"AR반경": radius, "MA반경": ma if q else np.nan,
                                    "최적화": r.mle_settings["optimizer"], "반복": it, "경고": " | ".join(dict.fromkeys(str(a.message) for a in log))}


def own(w, x, future):
    """조건부 최소제곱. VAR(1)에서 다른 질환의 계수만 0으로 제한한다."""
    paths, errors, roots = {}, {}, {}
    for col in COLS:
        v = w[col].to_numpy()
        a = np.column_stack([np.ones(len(v)-1), v[:-1], x.to_numpy()[1:]])
        beta, _, rank, _ = np.linalg.lstsq(a, v[1:], rcond=None)
        if rank < a.shape[1]:
            raise ValueError("AR 설계행렬 선형 종속")
        roots[col] = abs(beta[1])
        errors[col] = v[1:] - a @ beta
        path = [v[-1]]
        for row in future.to_numpy():
            path.append(beta[0] + beta[1] * path[-1] + row @ beta[2:])
        paths[col] = path[1:]
    return pd.DataFrame(paths, index=future.index), pd.DataFrame(errors), roots


def fixed_reference(train, calendar, col):
    """공용 질환 노트북에서 확인한 사양을 모든 원점에 고정한 사후 비교."""
    idx = COLS.index(col)
    orders = [(0,1,2), (2,1,[1,6]), (0,1,3), (2,1,1)]
    seasonal = [(1,0,0,12), (0,1,1,12), (1,0,0,12), (0,0,0,12)]
    c = nt.Candidate("질환별 고정", orders[idx], seasonal[idx], use_exog=True)
    end = train.index[-1]
    if idx == 1:
        x = eye.design(calendar, c, end, "초기 감쇠")
    else:
        x = nd.design(calendar, c, end, 3 if idx == 3 else 0)
    fit, warning = nd.fit(train, x.loc[:end], c)
    diag = nd.diagnostics(fit, train, x.loc[:end], c)
    pred = nd.forecast(fit, x.iloc[len(train):]).pred
    return pred, {**diag, "경고": warning}


def origin(train, calendar, run_state=True, include_reference=True):
    z, w, x, f = prepare(train, calendar)
    ev = f.index
    preds, diagnostics, coefficients = {}, [], []
    def record(model, col, pred, **info):
        if not pred.index.equals(ev) or not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError("예측 날짜·값 확인")
        preds[model, col] = pred
        diagnostics.append(dict(모형=model, 질환=col, 상태="계산 완료", **info))

    def fail(model, error, cols):
        for col in cols:
            diagnostics.append(dict(모형=model, 질환=col, 상태="제외", 오류=str(error)))

    for col in COLS:
        record("전년동월", col, nt.seasonal_naive_origin(train[col], ev))
        for model in ("SES", "HWES", "HWES-damped"):
            try:
                fit = mv.fit_es(z[col], model.split("-")[0], seasonal_periods=12, trend="-" in model)
                if not fit.mle_retvals.success:
                    raise ValueError("지수평활 미수렴")
                record(model, col, np.expm1(fit.forecast(24)))
            except ERRORS as e:
                fail(model, e, [col])
        if include_reference:
            try:
                pred, info = fixed_reference(train[col], calendar, col)
                record("질환별 고정", col, pred, **info)
            except ERRORS as e:
                fail("질환별 고정", e, [col])

    for exog in (False, True):
        xx, ff = (x, f) if exog else (x.iloc[:, :0], f.iloc[:, :0])
        xt = xx if exog else None
        st = mv.input_stationarity(w, xt)
        models = ["ARX","VARX"] if exog else ["AR","VAR"]
        if run_state and exog:
            models += ["VARMAX(1,0)", "VARMAX(1,1)"]
        for model in models:
            try:
                meta = {}
                if model in ("AR", "ARX"):
                    path, resid, roots = own(w, xx, ff)
                elif model in ("VAR", "VARX"):
                    r = VAR(w, exog=xt).fit(1, trend="c")
                    path = pd.DataFrame(r.forecast(w.iloc[-1:].to_numpy(), 24,
                        exog_future=ff.to_numpy() if exog else None), index=ev, columns=COLS)
                    resid = r.resid
                    roots = dict.fromkeys(COLS, max(abs(np.linalg.eigvals(r.coefs[0]))))
                    meta["보정 포트맨토 p"] = r.test_whiteness(12, adjusted=True).pvalue
                    meta["다변량 정규성 p"] = r.test_normality().pvalue
                    for i, target in enumerate(COLS):
                        for j, source in enumerate(COLS):
                            coefficients.append(dict(모형=model, 대상=target, 시차변수=source, 계수=r.coefs[0,i,j]))
                else:
                    path, resid, meta = state_fit(w, x, f, int(model[-2]))
                    roots = dict.fromkeys(COLS, meta.pop("AR반경"))
                level = np.expm1(path.cumsum().add(z.iloc[-1], axis=1))
                lb = mv.residual_lb(resid, (12,24))
                if not np.isfinite(level).all().all() or (level < 0).any().any():
                    raise ValueError("경로 이상")
                for col, short in zip(COLS, NAMES):
                    stable = bool(roots[col] < 1/1.000001)
                    ok = st.loc[col, "정상"] if model in ("AR","ARX") else st["정상"].all()
                    record(model, col, level[col], **meta, **st.loc[col].to_dict(),
                           AR반경=roots[col], 입력및근통과=bool(stable and ok),
                           LB12=lb.loc[short].iloc[0], LB24=lb.loc[short].iloc[1],
                           JB=jarque_bera(resid[col]).pvalue)
            except ERRORS as e:
                fail(model, e, COLS)
    return preds, pd.DataFrame(diagnostics), pd.DataFrame(coefficients)


PAIRS = [
    ("AR", "ARX"), ("AR", "VAR"), ("ARX", "VARX"), ("VAR", "VARX"),
    ("VARX", "VARMAX(1,1)"), ("VARMAX(1,0)", "VARMAX(1,1)"),
    ("질환별 고정", "VARX"), ("전년동월", "VARX"),
]


def averages(scores):
    full = scores.loc[scores.기간.eq("전체")]
    v = full.pivot(index=["질환","모형"], columns="원점", values="MASE")
    orig = ["2018-08","2019-08","2020-08","2022-08"]
    v = v.reindex(columns=orig)
    v["롤링평균"] = v[orig[:3]].mean(axis=1, skipna=False)
    return v.rename(columns={"2020-08":"검증","2022-08":"테스트"}).reset_index()


def contrasts(table):
    rows = []
    for a,b in PAIRS:
        for disease in NAMES:
            part = table.loc[table.질환.eq(disease)].set_index("모형").reindex([a,b])
            row = dict(질환=disease, 비교=f"{a} → {b}")
            for key in ("검증","롤링평균","테스트"):
                before, after = part[key]
                row[key+" MASE 감소"] = before - after
                row[key+" 개선율(%)"] = 100*(1-after/before) if before > 0 else np.nan
            v = part[["2018-08","2019-08","검증"]]
            row["세 원점 개선 횟수"] = (v.loc[a] > v.loc[b]).sum() if v.notna().all().all() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def run(monthly, run_state=True, include_reference=True, progress=print):
    """동일한 예측 원점과 목표월을 평가한다. 모형 선택이나 테스트 재튜닝은 하지 않는다."""
    if not monthly.index.equals(pd.date_range("2014-01", periods=128, freq="MS")):
        raise ValueError("2014-01~2024-08 월별 연속 자료 필요")
    y = monthly[COLS].astype(float)
    if not np.isfinite(y).all().all() or (y < 0).any().any():
        raise ValueError("목표값 결측·음수")
    scores, paths, diagnostics, coefficients = [], [], [], []
    for n in ORIGINS:
        train = y.iloc[:n]
        end = train.index[-1].strftime("%Y-%m")
        progress(f"{end} · {n}개월 학습 시작")
        preds, diag, coef = origin(train, monthly[CALENDAR].iloc[:n+24], run_state, include_reference)
        diagnostics.append(diag.assign(원점=end))
        coefficients.append(coef.assign(원점=end))
        for (model,col), pred in preds.items():
            truth = y[col].iloc[n:n+24]
            if not pred.index.equals(truth.index):
                raise ValueError("평가 월 불일치")
            keys = dict(원점=end, 질환=col, 모형=model)
            paths.append(pd.DataFrame(dict(**keys, 월=truth.index, 실제=truth.values, 예측=pred.values,
                                           예측개월=np.arange(1,25))))
            for label, sl in (("전체",slice(None)),("1년차",slice(12)),("2년차",slice(12,None))):
                metrics = nt.metrics(truth.iloc[sl],pred.iloc[sl],train[col],m=12)
                scores.append(dict(**keys, 기간=label, **metrics,
                                   평균편향=(pred-truth).iloc[sl].mean(), 분모=train[col].diff(12).abs().mean()))
    scores = pd.DataFrame(scores)
    diag = pd.concat(diagnostics,ignore_index=True)
    paths = pd.concat(paths,ignore_index=True)
    coef = pd.concat(coefficients,ignore_index=True)
    for frame in (scores, diag, paths, coef):
        for key in ("질환","대상","시차변수"):
            if key in frame:
                frame[key] = frame[key].replace(dict(zip(COLS,NAMES)))
    table = averages(scores)
    return {"scores":scores, "paths":paths, "diagnostics":diag, "coefficients":coef,
            "summary":table, "comparisons":contrasts(table)}


def report(tables):
    comp = tables["comparisons"]
    lines = ["# 월별 진료건수 예측 비교", "",
             "아래 값은 MASE 개선율(%)이다. 양수면 오른쪽 모형의 오차가 작다. —는 비교 불가다.",
             "", "| 비교 | 질환 | 검증 | 롤링 평균 | 기존 테스트 |", "|---|---|---:|---:|---:|"]
    for _, row in comp.iterrows():
        values = [row[k+" 개선율(%)"] for k in ("검증", "롤링평균", "테스트")]
        cells = [f"{v:+.2f}" if np.isfinite(v) else "—" for v in values]
        lines.append("| " + " | ".join([row["비교"], row["질환"], *cells]) + " |")
    lines.extend(["", "## 다른 세 질환의 과거 정보", ""])
    for _, row in comp.loc[comp.비교.eq("ARX → VARX")].iterrows():
        count = row["세 원점 개선 횟수"]
        if pd.notna(count):
            lines.append(f"- {row['질환']}에서 세 원점 중 {int(count)}회 VARX의 MASE가 더 작았다.")
    lines.extend(["", "## 해석 범위", "",
                  "사양은 10번 결과를 참고해 고정했다. 검증창이 겹치며 2020년 8월은 롤링 평균에도 포함된다. "
                  "기존 테스트를 재평가한 탐색 결과로 신규 기간의 성능과 인과관계를 확증하지 않는다.",
                  "입력 및 잔차 조건 미충족 모형도 동일 조건 비교에 포함한다. diagnostics.csv의 검정과 수렴 기록을 함께 확인한다. "
                  "MA 효과는 동일 추정법인 VARMAX(1,0)과 (1,1)을 대조한다."])
    errors = tables["diagnostics"].query("상태 == '제외'")
    for (origin, model), part in errors.groupby(["원점", "모형"]):
        lines.append(f"- {origin} {model} 제외 질환 {', '.join(part.질환)}")
    return "\n".join(lines)+"\n"
