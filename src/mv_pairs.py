"""감기와 한 질환을 독립적인 2차원 시스템으로 적합한다."""

from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import chi2, jarque_bera
from statsmodels.tsa.api import VAR
import mv_search as ms
from mv_shrink import lasso

# j는 공용 TARGET_COLS에서 감기와 짝을 지을 질환의 위치다.
FOCUS = {
    1: (("d1", 4, "fraction+pulse"), 4, "Sparse", 0.01),
    2: (("d1", 5, "fraction:cal"), 5, "Bayesian", 0.1),
}


def estimate(y, x, lags, q):
    """q codes the MA structure (0 absent, 1 diagonal, 2 shared), never an MA order."""
    n = len(y)
    h = max(lags)
    a = np.column_stack([np.ones(n - h), x[h:]] + [y[h - j : n - j] for j in lags])
    b = y[h:]
    if len(a) - a.shape[1] - int(q > 0) < 8 or np.linalg.matrix_rank(a) != a.shape[1]:
        raise ValueError("rank/df")
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    theta = np.zeros(2)
    e = b - a @ beta
    if q:

        def solve(v):
            z = lfilter([1.0], [1.0, v], np.column_stack([a, b]), axis=0)
            left, right = z[:, :-2], z[:, -2:]
            coef = np.linalg.lstsq(left, right, rcond=None)[0]
            return coef, right - left @ coef

        def costs(v):
            err = solve(v)[1]
            cross = err.T @ err
            return np.array([cross[0, 0], cross[1, 1], np.linalg.slogdet(cross)[1]])

        grid = np.linspace(-0.99999, 0.99999, 41)
        scores = np.array([costs(v) for v in grid])
        for ix in ([2] if q == 2 else [0, 1]):
            vc = scores[:, ix]
            trials = [(vc[0], grid[0]), (vc[-1], grid[-1])]
            for i in range(1, len(grid) - 1):
                if (
                    vc[i] <= vc[i - 1]
                    and vc[i] <= vc[i + 1]
                    or (i == 1 and vc[0] < vc[1])
                    or (i == len(grid) - 2 and vc[-1] < vc[-2])
                ):
                    opt = minimize_scalar(
                        lambda v: costs(v)[ix],
                        bounds=(grid[i - 1], grid[i + 1]),
                        method="bounded",
                        options={"xatol": 1e-7},
                    )
                    if opt.success:
                        trials.append((opt.fun, opt.x))
            loss, v = min(trials)
            if not np.isfinite(loss) or abs(v) > 0.99998:
                raise ValueError("MA boundary/convergence")
            if q == 2:
                theta[:] = v
                beta, e = solve(v)
            else:
                theta[ix] = v
                best, err = solve(v)
                beta[:, ix], e[:, ix] = best[:, ix], err[:, ix]
    comp = np.eye(2 * h, k=-2)
    for j, block in zip(lags, np.split(beta[1 + x.shape[1] :], len(lags))):
        comp[:2, 2 * (j - 1) : 2 * j] = block.T
    return beta, theta, e, float(max(abs(np.linalg.eigvals(comp))))


def diagnostics(e, r, q, NAMES):
    n = len(e)
    u = e - e.mean(axis=0)
    cov = u.T @ u / n
    z = np.linalg.solve(np.linalg.cholesky(cov), u.T).T
    joint = chi2.sf(
        n * ((z**3).mean(0) ** 2 / 6 + ((z**4).mean(0) - 3) ** 2 / 24).sum(), 4
    )
    ss = (u * u).sum(0)
    lb, port = np.zeros(2), 0.0
    out = dict(JointJB=joint)
    for h in range(1, 25):
        lb += ((u[h:] * u[:-h]).sum(0) / ss) ** 2 / (n - h)
        port += np.sum((z[h:].T @ z[:-h]) ** 2) / (n - h)
        if h in (12, 24):
            out["Port" + str(h)] = chi2.sf(port, 4 * (h - r) - (0, 2, 1)[q])
            for col, pv in zip(NAMES, chi2.sf(n * (n + 2) * lb, h)):
                out[col + "LB" + str(h)] = pv
    out.update({col + "JB": v for col, v in zip(NAMES, jarque_bera(u, axis=0).pvalue)})
    return out


def variables(m, n, cfg, j, forecast=False):
    kind, k, event = cfg
    z = np.log1p(m[[ms.COLS[0], ms.COLS[j]]].iloc[:n])
    w = z.diff(12).diff().dropna() if kind == "mixed" else ms.pipe.transform(z, kind)
    x = ms.design(
        m[ms.CAL].iloc[: n + 24 * int(forecast)], z.index[-1], kind, k, event
    ).loc[w.index[0] :]
    return z, w, x


FAMILIES = {
    "Sparse": (0.01, 0.03, 0.07, 0.15),
    "Bayesian": (0.1, 1.0, 10.0, 50.0),
    "Restricted": ("first",),
    "Regime": (0.1, 1.0, 10.0, 50.0),
}
WINDOWS = (80, 104)


def radius(block, lags):
    m = 2 * max(lags)
    comp = np.eye(m, k=-2)
    for lag, b in zip(lags, np.split(block, len(lags))):
        comp[:2, 2 * (lag - 1) : 2 * lag] = b.T
    return float(max(abs(np.linalg.eigvals(comp))))


def fit(y, x, phase, lags, family, param):
    """Conjugate matrix-normal AR prior or L1/zero restrictions, flat calendar terms."""
    h, n = max(lags), len(y)
    d = np.column_stack([np.ones(n - h), x[h:]])
    if np.linalg.matrix_rank(d) != d.shape[1]:
        raise ValueError("calendar rank")
    scale = y.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("scale")
    v = y / scale
    a = np.column_stack([v[h - j : n - j] for j in lags])
    regime = family == "Regime"
    if regime:
        if len(np.unique(phase[h:])) < 2:
            raise ValueError("single regime")
        a = np.column_stack([a, phase[h:, None] * a[:, :2]])
    target = v[h:]
    Q = np.linalg.qr(d, mode="reduced")[0]
    z = a - Q @ (Q.T @ a)
    b = target - Q @ (Q.T @ target)
    if family == "Sparse":
        beta = lasso(z, b, float(param))
    elif family == "Restricted":
        beta = np.zeros((z.shape[1], 2))
        for i in range(2):
            mask = [(j == i or lag == 1) for lag in lags for j in range(2)]
            coef, _, rank, _ = np.linalg.lstsq(z[:, mask], b[:, i], rcond=None)
            if rank != sum(mask):
                raise ValueError("restricted rank")
            beta[mask, i] = coef
    elif family in ("Bayesian", "Regime"):
        # Relative prior precision grows with lag. Extra first-lag regime effects
        # have four times the baseline precision.
        weights = np.repeat(list(lags) + ([4] if regime else []), 2)
        beta = np.linalg.solve(z.T @ z + float(param) * np.diag(weights), z.T @ b)
    else:
        raise ValueError("family")
    det = np.linalg.lstsq(d, target - a @ beta, rcond=None)[0]
    resid = (target - a @ beta - d @ det) * scale
    beta = beta / np.tile(scale, len(beta) // 2)[:, None] * scale
    ar = beta[: 2 * len(lags)]
    root = radius(ar, lags)
    if regime:
        active = ar.copy()
        active[:2] += beta[-2:]
        root = max(root, radius(active, lags))
    return beta, det * scale, resid, root


def scan(m, j, full=False, progress=print):
    """Quick mode refits a previously identified specification, never a new search."""
    cfg0, p0, fam0, param0 = FOCUS[j]
    rows, inputs = [], []
    names = ["감기", ms.NAMES[j]]
    configs = list(ms.configs()) + list(ms.extra()) if full else [cfg0]
    for num, cfg in enumerate(configs):
        if num % 20 == 0:
            progress(f"{num+1}/{len(configs)} {cfg}")
        kind, k, event = cfg
        data = {}
        for n in WINDOWS:
            z, w, x = variables(m, n, cfg, j)
            st = ms.mv.input_stationarity(w, x)
            inputs.append(
                dict(
                    j=j,
                    kind=kind,
                    k=k,
                    event=event,
                    n=n,
                    passed=st["정상"].all(),
                    **{
                        name + f: float(st.loc[c, f])
                        for name, c in zip(names, w.columns)
                        for f in ("ADF p", "KPSS p")
                    },
                )
            )
            if inputs[-1]["passed"]:
                data[n] = (w, x)
        if len(data) < 2:
            continue
        if full:
            for p, lags in ms.LAGS:
                for q in (0, 1, 2):
                    family = "VAR" + ("MA" if q else "") + ("X" if k >= 0 else "")
                    model = f"{names[1]} {family} {kind} K{k} {event} {lags} ma{q}"
                    for n, (w, frame) in data.items():
                        y, x = w.to_numpy(), frame.to_numpy()
                        a = dict(
                            j=j,
                            model=model,
                            family=family,
                            n=n,
                            kind=kind,
                            k=k,
                            event=event,
                            p=p,
                            s12=12 in lags,
                            ma=q,
                            passed=False,
                        )
                        rows.append(a)
                        try:
                            beta, ma, e, ar = estimate(y, x, lags, q)
                            d = diagnostics(e, len(lags), q, names)
                            bad = [name for name, v in d.items() if not v >= 0.05]
                            if not max(ar, max(abs(ma))) < ms.LIMIT:
                                bad.append("roots")
                            a.update(
                                AR=ar,
                                MA=max(abs(ma)),
                                **d,
                                passed=not bad,
                                reason=",".join(bad),
                            )
                        except (ValueError, np.linalg.LinAlgError) as exc:
                            a["reason"] = str(exc)

        for n, (w, x) in data.items():
            phase = (m.covid_days / m.n_days >= 0.5).loc[w.index].values.astype(float)
            for (p, lags), family in product(ms.LAGS, FAMILIES):
                if not full and (p != p0 or 12 not in lags or family != fam0):
                    continue
                if family == "Restricted" and len(lags) == 1:
                    continue
                for param in FAMILIES[family]:
                    if not full and param != param0:
                        continue
                    key = f"{ms.NAMES[j]} {family} {kind} K{k} {event} {lags} {param}"
                    row = dict(
                        j=j,
                        n=n,
                        model=key,
                        kind=kind,
                        k=k,
                        event=event,
                        p=p,
                        s12=12 in lags,
                        family=family,
                        param=param,
                        passed=False,
                    )
                    rows.append(row)
                    try:
                        beta, _, e, root = fit(
                            w.values, x.values, phase, lags, family, param
                        )
                        diag = diagnostics(
                            e,
                            len(lags) + int(family == "Regime"),
                            0,
                            ["감기", ms.NAMES[j]],
                        )
                        fail = [key for key, pv in diag.items() if not pv >= 0.05]
                        if not root < ms.LIMIT:
                            fail.append("roots")
                        if not np.any(
                            beta * np.tile(1 - np.eye(2), (len(beta) // 2, 1))
                        ):
                            fail.append("no cross-lag")
                        row.update(
                            AR=root, **diag, passed=not fail, reason=",".join(fail)
                        )
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        row["reason"] = str(exc)

    return pd.DataFrame(inputs), pd.DataFrame(rows)


def forecast(m, n, j, cfg, lags, q=0):
    z, w, x = variables(m, n, cfg, j, True)
    y = w.to_numpy()
    beta, theta, e, ar = estimate(y, x.loc[w.index].to_numpy(), lags, q)
    if ar >= ms.LIMIT:
        raise ValueError("roots")
    history = list(y)
    for i, xf in enumerate(x.iloc[-24:].to_numpy()):
        row = np.concatenate(([1.0], xf, *[history[-lag] for lag in lags]))
        history.append(row @ beta + (theta * e[-1] if i == 0 else 0))
    level = np.expm1(ms.pipe.restore(np.array(history[-24:]), z, cfg[0]))
    if not np.isfinite(level).all() or (level < 0).any():
        raise ValueError("forecast")
    return pd.DataFrame(level, index=x.index[-24:], columns=z.columns)


def fixed(m, j):
    stats, cv = [], []
    names = ["감기", ms.NAMES[j]]
    cfg = ("d1", 4, "step")
    for n in (56, 68, 80, 104):
        z, w, x = variables(m, n, cfg, j)
        model = VAR(w, exog=x).fit(1, trend="c")
        corr = m[z.columns].iloc[:n].corr().iloc[0, 1]
        det = np.column_stack((np.ones(len(x)), x))
        adj = w.to_numpy() - det @ np.linalg.lstsq(det, w.to_numpy(), rcond=None)[0]
        beta, ma, e, root = estimate(w.to_numpy(), x.to_numpy(), (1,), 0)
        d = diagnostics(e, 1, 0, names)
        np.testing.assert_allclose(e, model.resid, atol=1e-9)
        for h in (12, 24):
            np.testing.assert_allclose(
                d["Port" + str(h)], model.test_whiteness(h, adjusted=True).pvalue
            )
        np.testing.assert_allclose(d["JointJB"], model.test_normality().pvalue)
        stats.append(
            dict(
                pair=names[1],
                n=n,
                r=corr,
                r_logdiff=w.corr().iloc[0, 1],
                r_adjusted=np.corrcoef(adj.T)[0, 1],
                other_to_cold_p=model.test_causality(0, [1]).pvalue,
                cold_to_other_p=model.test_causality(1, [0]).pvalue,
                **d,
            )
        )
        if n == 104:
            continue
        pred = forecast(m, n, j, cfg, (1,))
        xf = variables(m, n, cfg, j, True)[2].iloc[-24:]
        np.testing.assert_allclose(
            pred,
            np.expm1(
                z.iloc[-1].to_numpy()
                + model.forecast(w.values[-1:], 24, exog_future=xf.values).cumsum(0)
            ),
        )
        for name, c in zip(names, z.columns):
            a = np.column_stack((np.ones(len(x) - 1), x.values[1:], w[c].values[:-1]))
            b = np.linalg.lstsq(a, w[c].values[1:], rcond=None)[0]
            hist = [w[c].iloc[-1]]
            for row in xf.values:
                hist.append(np.r_[1.0, row, hist[-1]] @ b)
            own = pd.Series(
                np.expm1(z[c].iloc[-1] + np.cumsum(hist[1:])), index=xf.index
            )

            def mase(f):
                return ms.nt.metrics(m[c].iloc[n : n + 24], f, m[c].iloc[:n], m=12)[
                    "MASE"
                ]

            cv.append(
                dict(pair=names[1], target=name, n=n, ARX=mase(own), VARX=mase(pred[c]))
            )

    return pd.DataFrame(stats), pd.DataFrame(cv)


def pred_reduced(m, n, r, lags):
    z, w, x = variables(m, n, (r.kind, r.k, r.event), r.j, True)
    phase = (m.covid_days / m.n_days >= 0.5).loc[w.index].values.astype(float)
    fam = r.family
    if fam == "Regime" and not phase.any():
        fam = "Bayesian"
    beta, det, _, ar = fit(w.values, x.loc[w.index].values, phase, lags, fam, r.param)
    if not ar < ms.LIMIT:
        raise ValueError("roots")
    hist = list(w.values)
    for row in x.iloc[-24:].values:
        a = [hist[-lag] for lag in lags]
        if fam == "Regime":
            a.append(phase[-1] * hist[-1])
        hist.append(np.r_[1.0, row] @ det + np.concatenate(a) @ beta)
    level = np.expm1(ms.pipe.restore(np.array(hist[-24:]), z, r.kind))
    if not np.isfinite(level).all() or (level < 0).any():
        raise ValueError("forecast")
    return pd.DataFrame(level, index=x.index[-24:], columns=z.columns)


def validate(m, d):
    if d.empty:
        return d, pd.DataFrame(), pd.DataFrame()
    passing = ms.summary(d)[1]
    chosen = d[d.model.isin(passing)]
    items = []
    for row in chosen[chosen.n == 80].itertuples():
        lags = tuple(range(1, row.p + 1)) + ((12,) if row.s12 else ())
        for n in (56, 68, 80):
            rec = dict(
                model=row.model,
                pair=ms.NAMES[row.j],
                family=row.family,
                n=n,
                cold=np.nan,
                other=np.nan,
                error="",
            )
            try:
                if row.family.startswith("VAR"):
                    pred = forecast(
                        m, n, row.j, (row.kind, row.k, row.event), lags, int(row.ma)
                    )
                else:
                    pred = pred_reduced(m, n, row, lags)
                rec["cold"], rec["other"] = [
                    ms.nt.metrics(m[c].iloc[n : n + 24], pred[c], m[c].iloc[:n], m=12)[
                        "MASE"
                    ]
                    for c in pred
                ]
            except (ValueError, np.linalg.LinAlgError) as exc:
                rec["error"] = str(exc)
            items.append(rec)
    if items:
        cv = pd.DataFrame(items)

        rank = cv.groupby(["pair", "family", "model"])[["cold", "other"]].agg(
            lambda a: a.mean(skipna=False)
        )
        rank["mean"] = rank.mean(axis=1, skipna=False)

        return chosen, cv, rank.sort_values("mean").reset_index()
    return chosen, pd.DataFrame(), pd.DataFrame()


def frequency(d, j):
    rows = []
    for end in ("2020-08", "2022-08"):
        raw = d.loc[:end]
        s = raw[[ms.COLS[0], ms.COLS[j]]]
        design = pd.get_dummies(s.index.dayofweek, dtype=float).to_numpy()
        a = np.column_stack([design, raw.is_holiday.astype(float)])
        resid = s.to_numpy() - a @ np.linalg.lstsq(a, s.to_numpy(), rcond=None)[0]
        for name, t in [
            ("daily", s),
            ("daily_weekday_holiday_adjusted", pd.DataFrame(resid, columns=s.columns)),
            ("weekly_complete", s.resample("W-SUN").sum().iloc[1:-1]),
            ("monthly", s.resample("MS").sum()),
        ]:
            rows.append(dict(end=end, series=name, n=len(t), r=t.corr().iloc[0, 1]))
    f = pd.DataFrame(rows)

    return f
