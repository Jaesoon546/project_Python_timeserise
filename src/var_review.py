"""Monthly NHIS VAR diagnostics. Only the first 104 months enter this module."""

import warnings
from itertools import permutations, product

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.api import VAR
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
from statsmodels.tsa.vector_ar.vecm import select_coint_rank, VECM

try:
    from . import nhis_ts as nt
except ImportError:
    import nhis_ts as nt


def order(w, x=None):
    """Choose lags anew using observations available at this origin."""
    return max(1, int(VAR(w, exog=x).select_order(6).bic))


def stationarity(z):
    rows = []
    for name, s in z.items():
        za = zivot_andrews(s, maxlag=6, regression="c")
        for label, v in [
            ("level", s),
            ("D1", s.diff()),
            ("D12", s.diff(12)),
            ("D12+D1", s.diff(12).diff()),
        ]:
            v = v.dropna()
            a = adfuller(v, maxlag=6, autolag="BIC")[1]
            b = kpss(v, regression="c", nlags="auto")[1]
            rows.append(
                dict(
                    series=name,
                    transform=label,
                    adf=a,
                    kpss=b,
                    stationary=a < 0.05 and b >= 0.05,
                    acf1=v.autocorr(),
                    break_month=(
                        s.index[za[4]].strftime("%Y-%m") if label == "level" else ""
                    ),
                    za_p=za[1] if label == "level" else np.nan,
                )
            )
    return pd.DataFrame(rows)


def cointegration(z, st):
    # Conservative gate. No automatic VECM if tests disagree or breaks matter.
    level = st[st["transform"] == "level"]
    supported = bool(
        ((level.adf >= 0.05) & (level.kpss < 0.05) & (level.za_p >= 0.05)).all()
        and st[st["transform"] == "D1"].stationary.all()
    )
    ranks, issues = [], []
    for lag in range(1, 6):
        with warnings.catch_warnings(record=True) as log:
            warnings.simplefilter("always")
            try:
                rank = select_coint_rank(z, 0, lag).rank
            except (ValueError, np.linalg.LinAlgError):
                rank = np.nan
        issue = not np.isfinite(rank) or any(w.category.__name__ == "ComplexWarning" for w in log)
        issues.append(issue)
        ranks.append(np.nan if issue else rank)
    use = supported and not any(issues) and len(set(ranks)) == 1 and 0 < ranks[0] < z.shape[1]
    return pd.DataFrame(
        dict(
            diff_lag=range(1, 6),
            rank=ranks,
            numerical_warning=issues,
            trends_if_I1=z.shape[1] - np.array(ranks),
            I1_supported=supported,
            vecm_allowed=use,
        )
    )


def sensitivity(r, labels):
    """All Cholesky orderings via column permutations of the impact matrix."""
    cov = np.asarray(r.sigma_u)
    ma = r.ma_rep(12)
    girf = ma @ (cov / np.sqrt(np.diag(cov)))
    rows, impulse = [], []
    for i, j in np.ndindex(cov.shape):
        for h in range(13):
            impulse.append((labels[i], labels[j], h, girf[h, i, j]))
    for perm in permutations(range(len(labels))):
        undo = np.argsort(perm)
        impact = np.linalg.cholesky(cov[np.ix_(perm, perm)])[undo][:, undo]
        power = ((ma[:12] @ impact) ** 2).sum(axis=0)
        shares = power / power.sum(axis=1, keepdims=True)
        for i, j in np.ndindex(cov.shape):
            rows.append(
                ("".join(map(str, perm)), labels[i], labels[j], 100 * shares[i, j])
            )
    raw = pd.DataFrame(rows, columns=["ordering", "target", "shock", "pct"])
    summary = (
        raw.groupby(["target", "shock"]).pct.agg(["min", "median", "max"]).reset_index()
    )
    return (
        raw,
        summary,
        pd.DataFrame(impulse, columns=["target", "shock", "month", "log_response"]),
    )


def design(m, n, k, policy):
    x = nt.make_exog_monthly(m.iloc[: n + 24], fourier_k=k, use_covid=policy != "omit")
    if policy == "hold":
        x.loc[x.index[n:], "covid"] = x.covid.iloc[n - 1]
    return x.loc[:, x.iloc[:n].nunique() > 1].to_numpy()


def diagnose(r):
    root = float(min(abs(r.roots)))
    return dict(
        min_root=root,
        stable=root > 1,
        white12=r.test_whiteness(12).pvalue,
        adjusted12=r.test_whiteness(12, adjusted=True).pvalue,
        normal=r.test_normality().pvalue,
    )


def run(m):
    m = m.iloc[:104].copy()
    if not m.index.equals(pd.date_range("2014-01-01", periods=104, freq="MS")):
        raise ValueError("2014-01 ~ 2022-08 월별 날짜 확인 필요")
    y = m[nt.TARGET_COLS].to_numpy(float)
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("결측, 무한대 또는 음수 진료건수")
    scores, detail, roots, lb, gc, stats, ranks, errors = [], [], [], [], [], [], [], []
    tables = {}
    labels = nt.TARGET_COLS
    for n in (56, 68, 80):
        origin = m.index[n - 1].strftime("%Y-%m")
        train = y[:n]
        z = np.log1p(train)
        scale = np.abs(train[12:] - train[:-12]).mean(0)
        if np.any(scale <= 0):
            raise ValueError(f"{origin} MASE 분모가 0입니다")
        st = stationarity(np.log1p(m[labels].iloc[:n]))
        rank = cointegration(z, st)
        stats.append(st.assign(origin=origin))
        ranks.append(rank.assign(origin=origin))
        losses = {}

        def score(name, pred, p=None, **info):
            if pred.shape != (24, 4) or not np.isfinite(pred).all() or (pred < 0).any():
                raise ValueError(f"{origin} {name} 예측 범위 오류")
            loss = np.abs(y[n : n + 24] - pred) / scale
            losses[name] = loss.mean(1)
            scores.append(
                dict(
                    origin=origin,
                    model=name,
                    lag=p,
                    MASE=loss.mean(),
                    year1=loss[:12].mean(),
                    year2=loss[12:].mean(),
                    **info,
                )
            )
            for c, val in zip(labels, loss.mean(0)):
                detail.append((origin, name, c, val))

        score("naive", np.tile(train[-12:], (2, 1)))
        for name, damped in (("HWES", False), ("HWES-damped", True)):
            hw = [
                ExponentialSmoothing(
                    v,
                    trend="add" if damped else None,
                    damped_trend=damped,
                    seasonal="add",
                    seasonal_periods=12,
                    initialization_method="estimated",
                ).fit()
                for v in z.T
            ]
            score(name, np.expm1(np.column_stack([fit.forecast(24) for fit in hw])))
        if rank.vecm_allowed.iloc[0]:
            lag = max(1, order(z) - 1)
            fit = VECM(
                z,
                k_ar_diff=lag,
                coint_rank=int(rank["rank"].iloc[0]),
                deterministic="co",
            ).fit()
            score("VECM exploratory", np.expm1(fit.predict(steps=24)), lag + 1)
        for diff in (False, True):
            w = z[12:] - z[:-12] if diff else z
            p = order(w)
            r = VAR(w).fit(p)
            path = r.forecast(w[-p:], 24)
            if diff:
                path[:12] += z[-12:]
                path[12:] += path[:12]
            name = "VAR-D12" if diff else "VAR-level"
            score(name, np.expm1(path), p, **diagnose(r))
            roots.extend((origin, name, q.real, q.imag) for q in r.roots)
        for policy in ("actual", "hold", "omit"):
            for k in range(4):
                x = design(m, n, k, policy)
                model = VAR(z, exog=x[:n])
                for rule in ("BIC", 1, 2, 4):
                    p = order(z, x[:n]) if rule == "BIC" else rule
                    name = f"{policy}-K{k}-p{rule}"
                    r = model.fit(p)
                    diag = diagnose(r)
                    pred = r.forecast(z[-p:], 24, exog_future=x[n:])
                    score(name, np.expm1(pred), p, **diag)
                    roots.extend((origin, name, q.real, q.imag) for q in r.roots)
                    if n == 80 and name == "actual-K0-p2":
                        raw, summary, girf = sensitivity(r, labels)
                        tables.update(fevd24=raw, fevd_range=summary, girf=girf)
                    if n == 80 and name in (
                        "actual-K0-p2",
                        "actual-K0-pBIC",
                        "hold-K2-p1",
                    ):
                        for i, j in permutations(range(4), 2):
                            pv = r.test_causality(j, i).pvalue
                            gc.append(
                                (
                                    name,
                                    labels[i],
                                    labels[j],
                                    pv,
                                    min(1, 12 * pv),
                                    diag["stable"] and diag["adjusted12"] >= 0.05,
                                )
                            )
                    for c, v in zip(labels, r.resid.T):
                        vals = acorr_ljungbox(
                            v, lags=[12, 24], return_df=True
                        ).lb_pvalue
                        lb.append((origin, name, c, *vals))
        for name, loss in losses.items():
            for h, d in enumerate(loss - losses["naive"], 1):
                errors.append((origin, name, h, d))
    tab = pd.DataFrame(scores)
    roll = tab.groupby("model").MASE.agg(["count", "mean"]).reset_index()
    roll.loc[roll["count"] != 3, "mean"] = np.nan  # 부분 결과는 순위에서 제외
    tables.update(
        scores=tab,
        rolling=roll.sort_values("mean"),
        stationarity=pd.concat(stats),
        johansen=pd.concat(ranks),
        roots=pd.DataFrame(roots, columns=["origin", "model", "real", "imag"]),
        by_disease=pd.DataFrame(detail, columns=["origin", "model", "series", "MASE"]),
        lb=pd.DataFrame(lb, columns=["origin", "model", "series", "p12", "p24"]),
        granger=pd.DataFrame(
            gc,
            columns=["model", "source", "target", "p", "bonferroni", "diagnostics_ok"],
        ),
        loss_gap=pd.DataFrame(
            errors, columns=["origin", "model", "horizon", "gap_vs_naive"]
        ),
    )
    tables["paired"] = paired(tables["loss_gap"])
    return tables


def paired(gaps):
    """Two non-overlapping forecast windows. Exploratory sign randomization only."""
    wide = (
        gaps[gaps.origin.isin(["2018-08", "2020-08"])]
        .groupby(["model", "origin"])
        .gap_vs_naive.mean()
        .unstack()
    )
    rows = []
    signs = np.array(list(product([-1, 1], repeat=2)))
    for name, row in wide.dropna().iterrows():
        if name == "naive":
            continue
        d = row.to_numpy()
        p = np.mean(abs(signs @ d) >= abs(d.sum()) - 1e-12)
        rows.append((name, *d, d.mean(), p))
    return pd.DataFrame(
        rows, columns=["model", "gap_2018", "gap_2020", "mean_gap", "p_exploratory"]
    )

