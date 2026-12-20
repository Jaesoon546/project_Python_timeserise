"""Validate saved monthly paths independently of notebook cell execution."""
import numpy as np
import pandas as pd

from rolling_audit import mase

ORIGINS = {56: "2018-08", 68: "2019-08", 80: "2020-08", 104: "2022-08"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_paths(paths, scores, series, model, target, windows=(56, 68, 80, 104)):
    """One monthly series per call. Also suitable for team notebooks."""
    def subset(frame):
        return frame[(frame["모형"] == model) & (frame["질환"] == target)]

    paths = subset(paths)
    scores = subset(scores)
    scores = scores[scores["기간"] == "전체"]
    require(len(paths) == len(windows)*24 and len(scores) == len(windows), "coverage")
    require(series.index.equals(pd.date_range("2014-01", periods=len(series), freq="MS")),
            "monthly index")
    results = []
    for n in windows:
        key = ORIGINS[n]
        block = paths[paths["원점"] == key].sort_values("월")
        dates = pd.DatetimeIndex(pd.to_datetime(block["월"]))
        actual = series.iloc[n:n+24].to_frame("value")
        require(len(actual) == 24 and dates.equals(actual.index), f"{key} dates")
        require(np.array_equal(actual.value.values, block["실제"].values), f"{key} actual")
        forecast = pd.DataFrame({"value": block["예측"].values}, index=dates)
        result = mase(series.iloc[:n].to_frame("value"), actual, forecast).item()
        expected = scores.loc[scores["원점"] == key, "MASE"].item()
        require(abs(result - expected) < 1e-6, f"{key} MASE")
        results.append(result)
    return results


def check_pair(folder, monthly, j):
    import mv_pairs as mp

    cv = pd.read_csv(folder/"eligible_cv.csv")
    eligible = pd.read_csv(folder/"eligible.csv")
    family = mp.FOCUS[j][2]
    rows = eligible[(eligible.family == family) & eligible.passed]
    require(sorted(rows.n) == [80, 104] and rows.model.nunique() == 1, "pair diagnostics")
    spec = rows[rows.n == 80].iloc[0]
    selected = cv[cv.model == spec.model]
    require(sorted(selected.n) == [56, 68, 80], "pair origins")
    for row in selected.itertuples():
        n = row.n
        lags = tuple(range(1, int(spec.p)+1)) + (12,)
        forecast = mp.pred_reduced(monthly.iloc[:n+24], n, spec, lags)
        y = monthly[forecast.columns]
        actual = mase(y.iloc[:n], y.iloc[n:n+24], forecast)
        require(np.allclose(actual, [row.cold, row.other], rtol=0, atol=1e-6), "pair MASE")
    rank = pd.read_csv(folder/"ranking.csv")
    saved = rank.loc[rank.model == spec.model, ["cold", "other"]]
    require(len(saved) == 1 and np.allclose(saved.iloc[0], selected[["cold", "other"]].mean(),
                                            rtol=0, atol=1e-6), "pair ranking")


def check_initial(folder, monthly):
    from mv_comparison import COLS

    split = pd.read_csv(folder/"05_split.csv")
    require(split["개월"].tolist() == [80, 24, 24], "split")
    paths = pd.read_csv(folder/"15_predictions.csv", index_col=0, header=[0, 1], parse_dates=True)
    scores = pd.read_csv(folder/"15_test.csv", index_col=[0, 1])
    scores = scores.rename(index={c.removesuffix("진료건수"): c for c in COLS}, level=1)
    require(len(paths) == 24 and len(paths.columns) >= 4, "test coverage")
    require(paths.columns.is_unique and scores.index.is_unique, "duplicates")
    require(set(paths.columns) == set(scores.index), "model coverage")
    for model in paths.columns.get_level_values(0).unique():
        observed = mase(monthly[COLS].iloc[:104], monthly[COLS].iloc[104:], paths[model])
        saved = scores.loc[model, "MASE"].reindex(COLS)
        require(np.allclose(observed, saved, rtol=0, atol=1e-6), "initial MASE")


def export_team(series, predictions, model, target, output):
    """Package four genuine out-of-origin forecasts from a team's notebook."""
    from pathlib import Path

    paths, scores = [], []
    require(set(predictions) == set(ORIGINS), "provide four original forecasts")
    for n, origin in ORIGINS.items():
        actual = series.iloc[n:n+24]
        pred = predictions[n]
        require(isinstance(pred, pd.Series), "indexed Series required")
        value = mase(series.iloc[:n].to_frame("y"), actual.to_frame("y"), pred.to_frame("y"))
        key = dict(원점=origin, 질환=target, 모형=model)
        paths.append(pd.DataFrame(dict(**key, 월=actual.index, 실제=actual.values, 예측=pred.values)))
        scores.append(dict(**key, 기간="전체", MASE=value.item()))
    p, s = pd.concat(paths, ignore_index=True), pd.DataFrame(scores)
    check_paths(p, s, series, model, target)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in [("paths", p), ("scores", s)]:
        table.to_csv(folder/f"{name}.csv", index=False, encoding="utf-8-sig", mode="x")
