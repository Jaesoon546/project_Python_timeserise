"""Retrospective sensitivity analysis, independent of the saved winner table."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import mv_pairs as mp
from rolling_audit import nested


def pair_study(monthly, j):
    if j not in (1, 2):
        raise ValueError("unknown pair")
    # Allow realized calendar only. Future policy and future targets are hidden.
    cols = [mp.ms.COLS[0], mp.ms.COLS[j]]
    y = monthly[cols].iloc[:104]
    calendar = monthly[mp.ms.CAL].iloc[:104].copy()

    def inputs(train, dates):
        index = train.index.append(dates)
        frame = calendar.loc[index].copy()
        frame.loc[dates, "covid_days"] = frame.loc[train.index[-1], "covid_days"]
        frame[cols] = train
        return frame

    def benchmark(train, dates):
        # Independent ARX(1) equations, as in mv_pairs.fixed.
        z, w, x = mp.variables(inputs(train, dates), len(train), ("d1", 4, "step"), j, True)
        pred = {}
        for c in cols:
            a = np.column_stack((np.ones(len(w)-1), x.loc[w.index].values[1:], w[c].values[:-1]))
            coef = np.linalg.lstsq(a, w[c].values[1:], rcond=None)[0]
            history = [w[c].iloc[-1]]
            for row in x.loc[dates].values:
                history.append(np.r_[1., row, history[-1]] @ coef)
            pred[c] = np.expm1(z[c].iloc[-1] + np.cumsum(history[1:]))
        return pd.DataFrame(pred, index=dates)

    def make_model(k, event, family, param, lags):
        spec = SimpleNamespace(j=j, kind="d1", k=k, event=event, family=family, param=param)

        def predict(train, dates):
            return mp.pred_reduced(inputs(train, dates), len(train), spec, lags)

        return predict

    grid = {}
    for k, event in [(4, "fraction+pulse"), (5, "fraction:cal")]:
        for family, penalties in [("Sparse", (.01, .07)), ("Bayesian", (.1, 10.))]:
            for param in penalties:
                for p in (1, 4, 5):
                    lags = tuple(range(1, p + 1)) + (12,)
                    name = f"{family}_K{k}_p{p}_L12_{param}"
                    grid[name] = make_model(k, event, family, param, lags)
    return nested(y, grid, benchmark)
