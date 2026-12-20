"""경계 입력 거부: 점수가 조용히 틀리게 나오는 경우를 모두 ValueError로 막는지 확인한다."""
import numpy as np
import pandas as pd
import pytest

from rolling_audit import mase


def frames(n_train=36, h=24):
    idx = pd.date_range("2014-01", periods=n_train + h, freq="MS")
    y = pd.DataFrame({"a": 100 + 10 * np.sin(np.arange(len(idx)) * np.pi / 6) + np.arange(len(idx))}, index=idx)
    return y.iloc[:n_train], y.iloc[n_train:], y.iloc[n_train:] * 1.05


def test_valid_input_scores():
    train, actual, pred = frames()
    assert np.isfinite(mase(train, actual, pred)).all()


@pytest.mark.parametrize("case, message", [
    ("series", "DataFrames"),
    ("empty", "empty horizon"),
    ("short", "13 training"),
    ("duplicate", "duplicate month"),
    ("unsorted", "unsorted"),
    ("overlap", "overlaps"),
    ("columns", "train columns"),
    ("nan_actual", "actual"),
    ("negative_actual", "actual"),
    ("dates", "forecast dates"),
    ("inf_forecast", "forecast"),
    ("negative_forecast", "forecast"),
    ("flat", "seasonal scale"),
])
def test_rejects(case, message):
    train, actual, pred = frames()
    if case == "series":
        train = train["a"]
    elif case == "empty":
        actual, pred = actual.iloc[:0], pred.iloc[:0]
    elif case == "short":
        train = train.iloc[-12:]
    elif case == "duplicate":
        actual = pd.concat([actual.iloc[:1], actual.iloc[:-1]])
        pred = actual.copy()
    elif case == "unsorted":
        actual, pred = actual.iloc[::-1], pred.iloc[::-1]
    elif case == "overlap":
        train = pd.concat([train, actual.iloc[:1]])
    elif case == "columns":
        train = train.rename(columns={"a": "b"})
    elif case == "nan_actual":
        actual = actual.copy(); actual.iloc[3, 0] = np.nan
    elif case == "negative_actual":
        actual = actual.copy(); actual.iloc[3, 0] = -1
    elif case == "dates":
        pred = pred.set_axis(pred.index + pd.offsets.MonthBegin(1))
    elif case == "inf_forecast":
        pred = pred.copy(); pred.iloc[0, 0] = np.inf
    elif case == "negative_forecast":
        pred = pred.copy(); pred.iloc[0, 0] = -5
    elif case == "flat":
        train = train * 0 + 7
    with pytest.raises(ValueError, match=message):
        mase(train, actual, pred)
