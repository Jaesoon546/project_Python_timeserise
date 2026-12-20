"""Rolling model selection. Callbacks see only past rows and the future date index."""
import numpy as np
import pandas as pd


def mase(train, actual, predicted):
    """MASE per column. Scale = mean |12-month difference| of the training data only.

    Rejects inputs that would silently give a wrong score: empty or duplicated periods,
    training rows on or after the first forecast month (leakage), fewer than 13 training
    months, and missing or negative actual values.
    """
    if not isinstance(train, pd.DataFrame) or not isinstance(actual, pd.DataFrame):
        raise ValueError("train and actual must be DataFrames")
    if actual.empty or len(train) < 13:
        raise ValueError("empty horizon or fewer than 13 training months")
    if not (train.index.is_unique and actual.index.is_unique):
        raise ValueError("duplicate month")
    if not (train.index.is_monotonic_increasing and actual.index.is_monotonic_increasing):
        raise ValueError("unsorted dates")
    if train.index[-1] >= actual.index[0]:
        raise ValueError("training data overlaps forecast period")
    if not train.columns.equals(actual.columns):
        raise ValueError("train columns")
    truth = actual.to_numpy(dtype=float)
    if not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("nonfinite or negative actual")
    if not isinstance(predicted, pd.DataFrame) or not predicted.index.equals(actual.index):
        raise ValueError("forecast dates")
    if not predicted.columns.equals(actual.columns):
        raise ValueError("forecast columns")
    values = predicted.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("nonfinite or negative forecast")
    scale = train.diff(12).abs().mean()
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("seasonal scale")
    error = (actual - predicted).abs().mean() / scale
    if not np.isfinite(error).all():
        raise ValueError("invalid score")
    return error


def nested(y, candidates, baseline, origins=(56, 68, 80), first=32, step=6):
    """Compare a frozen benchmark with selection by mean inner 24-month MASE."""
    if not candidates or first < 24 or step < 1 or not origins:
        raise ValueError("empty grid or invalid window")
    if not y.index.equals(pd.date_range(y.index[0], periods=len(y), freq="MS")):
        raise ValueError("monthly index")
    if not y.columns.is_unique or not np.isfinite(y.to_numpy()).all() or (y < 0).any().any():
        raise ValueError("invalid target")
    if min(origins) < first + 24 or max(origins) + 24 > len(y):
        raise ValueError("insufficient history")
    trials, scores = [], []

    def evaluate(fn, n):
        train, actual = y.iloc[:n].copy(), y.iloc[n:n + 24]
        prediction = fn(train.copy(), actual.index.copy())
        return mase(train, actual, prediction)

    for outer in origins:
        means = {}
        for name, fn in candidates.items():
            losses = []
            for inner in range(first, outer - 23, step):
                error, loss = "", np.nan
                try:
                    loss = float(evaluate(fn, inner).mean())
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    error = str(exc)
                trials.append(dict(outer=outer, inner=inner, model=name, loss=loss, error=error))
                losses.append(loss)
            if np.isfinite(losses).all():
                means[name] = float(np.mean(losses))
        if not means:
            raise ValueError(f"no eligible model at {outer}")
        winner = min(means, key=lambda key: (means[key], key))
        # Never replace the winner after examining the outer score.
        test = evaluate(candidates[winner], outer)
        ref = evaluate(baseline, outer)
        for column in y.columns:
            scores.append(dict(outer=outer, model=winner, target=column,
                               inner_mean=means[winner], mase=test[column],
                               baseline=ref[column], delta=test[column]-ref[column],
                               eligible=len(means)))
    return pd.DataFrame(trials), pd.DataFrame(scores)
