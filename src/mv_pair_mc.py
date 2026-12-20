"""Conditional simulation for the two selected bivariate estimators."""

import numpy as np
import pandas as pd
from scipy.stats import chi2
from mv_pairs import variables, fit


def batch(y, x, lags, fam, param):
    h = max(lags)
    q = np.linalg.qr(np.column_stack([np.ones(len(x) - h), x[h:]]), mode="reduced")[0]
    scale = y.std(axis=1, keepdims=True)
    v = y / scale
    a = np.concatenate([v[:, h - j : len(x) - j] for j in lags], axis=2)
    z = a - q @ (q.T @ a)
    b = v[:, h:] - q @ (q.T @ v[:, h:])
    if fam == "Sparse":
        sc = np.sqrt(np.mean(z * z, axis=1))
        u = z / sc[:, None, :]
        g = u.transpose(0, 2, 1) @ u / b.shape[1]
        rhs = u.transpose(0, 2, 1) @ b / b.shape[1]
        beta = np.zeros_like(rhs)
        for sweep in range(1500):
            for j in range(g.shape[1]):
                vj = rhs[:, j] - (g[:, j : j + 1] @ beta)[:, 0] + beta[:, j]
                beta[:, j] = np.sign(vj) * np.maximum(abs(vj) - param, 0.0)
            grad = g @ beta - rhs
            if (
                np.max(
                    np.where(
                        beta != 0,
                        abs(grad + param * np.sign(beta)),
                        np.maximum(abs(grad) - param, 0.0),
                    )
                )
                < 1e-7
            ):
                break
        else:
            raise ValueError("simulation convergence")
        beta = beta / sc[:, :, None]
    else:
        tr = z.transpose(0, 2, 1)
        beta = np.linalg.solve(tr @ z + param * np.diag(np.repeat(lags, 2)), tr @ b)
    return (b - z @ beta) * scale


def ports(e):
    u = e - e.mean(axis=1, keepdims=True)
    n = u.shape[1]
    t = u.transpose(0, 2, 1)
    z = np.linalg.solve(np.linalg.cholesky(t @ u / n), t)
    total = np.zeros(len(e))
    result = []
    for lag in range(1, 25):
        total += ((z[:, :, lag:] @ z[:, :, :-lag].transpose(0, 2, 1)) ** 2).sum(
            (1, 2)
        ) / (n - lag)
        if lag in (12, 24):
            result.append(total.copy())
    return np.array(result).T


def check(m, elig):
    rows = []
    if elig.empty:
        return pd.DataFrame()
    for row in elig[elig.family.isin(["Sparse", "Bayesian"])].itertuples():
        z, w, x = variables(m, row.n, (row.kind, row.k, row.event), row.j)
        y, x = w.values, x.values
        lags = tuple(range(1, row.p + 1)) + ((12,) if row.s12 else ())
        h = max(lags)
        b, c, e, ar = fit(y, x, None, lags, row.family, row.param)
        ref = ports(e[None])[0]
        np.testing.assert_allclose(
            chi2.sf(ref, 4 * (np.array([12, 24]) - len(lags))), [row.Port12, row.Port24]
        )
        fixed = np.column_stack([np.ones(len(e)), x[h:]]) @ c
        rng = np.random.default_rng(20261220 + row.n)
        sim = np.broadcast_to(y, (999, *y.shape)).copy()
        eps = rng.multivariate_normal(np.zeros(2), e.T @ e / len(e), size=(999, len(e)))
        for t, term in enumerate(fixed, h):
            sim[:, t] = term + eps[:, t - h]
            for ix, lag in enumerate(lags):
                sim[:, t] += sim[:, t - lag] @ b[2 * ix : 2 * ix + 2]
        err = batch(sim, x, lags, row.family, row.param)
        np.testing.assert_allclose(
            err[0], fit(sim[0], x, None, lags, row.family, row.param)[2], atol=1e-5
        )
        pv = (1 + (ports(err) >= ref).sum(axis=0)) / 1000
        rows.append(
            dict(
                model=row.model,
                n=row.n,
                Port12=row.Port12,
                Port24=row.Port24,
                MC12=pv[0],
                MC24=pv[1],
            )
        )

    return pd.DataFrame(rows)
