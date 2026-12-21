"""눈병의 계절 패턴과 최근 수준을 비교하는 개발 구간 전용 중첩 검증."""

import numpy as np
import pandas as pd
import disease_review as rv

PROFILE = "동월 중앙값"
ADJUST = "최근 수준 보정"
OPTIONS = (rv.BASE, PROFILE, ADJUST)
HORIZON = 24


def forecasts(history):
    """마지막 2~3개 관측 연도의 동월 패턴을 고정해 두 해에 반복한다."""
    if len(history) < 24 or not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("24개월 이상의 유효한 진료건수가 필요합니다.")
    future = pd.date_range(
        history.index[-1] + pd.offsets.MonthBegin(), periods=HORIZON, freq="MS"
    )
    seasonal = history.iloc[-36:].groupby(lambda t: t.month).median()
    profile = pd.Series(seasonal.loc[future.month].to_numpy(), index=future)
    # 같은 계절 위치의 직전 여섯 달을 기준으로 수준을 보정한다.
    recent = history.iloc[-6:]
    scale = seasonal.loc[recent.index.month].sum()
    if scale <= 0:
        raise ValueError("계절 수준 보정 분모가 0입니다.")
    return pd.DataFrame(
        {
            rv.BASE: rv.seasonal_naive_forecast(history, future),
            PROFILE: profile,
            ADJUST: profile * (recent.sum() / scale),
        }
    )


def choose(history):
    """내부 검증창의 마지막 달이 바깥 원점을 넘어가지 않게 한다."""
    rows = []
    for n in range(32, len(history) - HORIZON + 1, 6):
        train = history.iloc[:n]
        truth = history.iloc[n : n + HORIZON]
        scale = train.diff(12).abs().mean()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("내부 MASE 분모 오류")
        pred = forecasts(train)
        if not pred.index.equals(truth.index):
            raise ValueError("내부 예측월 오류")
        loss = pred.sub(truth, axis=0).abs().mean() / scale
        rows.append(dict(내부학습=n, 평가끝=n + HORIZON, **loss.to_dict()))
    scores = pd.DataFrame(rows)
    if not rows or not np.isfinite(scores[list(OPTIONS)]).all().all():
        raise ValueError("내부 검증 미완료")
    # 동률일 때는 OPTIONS 순으로 전년동월을 우선한다.
    return scores[list(OPTIONS)].mean().idxmin(), scores


def backtest(dev):
    """세 외부 원점에서 다시 고른다. 2022년 9월 이후의 관측은 허용하지 않는다."""
    if not dev.index.equals(pd.date_range("2014-01", periods=104, freq="MS")):
        raise ValueError("개발 구간 104개월만 전달하세요.")
    if not np.isfinite(dev).all() or (dev < 0).any():
        raise ValueError("개발 구간 결측·음수")
    records, folds, paths = [], [], []
    for n in rv.ORIGINS:
        train = dev.iloc[:n]
        selected, inner = choose(train)
        pred = forecasts(train)
        actual = dev.iloc[n : n + HORIZON]
        origin = train.index[-1].strftime("%Y-%m")
        folds.append(inner.assign(외부원점=origin))
        paths.append(pred.assign(원점=origin, 실제=actual, 선택예측=pred[selected]))
        for label, sl in [
            ("전체", slice(None)),
            ("1년차", slice(12)),
            ("2년차", slice(12, None)),
        ]:
            losses = {
                k: rv.score(train, actual.iloc[sl], pred[k].iloc[sl])["MASE"]
                for k in OPTIONS
            }
            records.append(
                dict(
                    원점=origin,
                    기간=label,
                    내부창=len(inner),
                    선택=selected,
                    선택MASE=losses[selected],
                    기준대비차이=losses[selected] - losses[rv.BASE],
                    **losses
                )
            )
    return pd.DataFrame(records), pd.concat(folds, ignore_index=True), pd.concat(paths)
