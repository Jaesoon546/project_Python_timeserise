"""5차 팀프로젝트 다변량·지수평활 모듈 (VAR, VARMA, VARMAX, SES, HWES).

공통 모듈 `nhis_ts` 의 분할(SPLIT), 지표(metrics), 월별 집계(to_monthly), 외생변수(make_exog_monthly) 를
그대로 쓰고, 네 질환을 한꺼번에 다루는 다변량 모형과 지수평활 모형에 필요한 함수만 더한다.

- 팀 공통 기준(월별): 월 합계, 학습 2014-01~2020-08 / 검증 2020-09~2022-08 / 테스트 2022-09~2024-08,
  원점에서 24개월을 한 번에 예측, 기준 = 전년 같은 달 반복, 주 지표 MASE(m=12).
- VAR / VARX(OLS), VARMA / VARMAX(상태공간 MLE), SES / HWES 를 같은 함수(var_rolling_forecast,
  statespace_rolling_forecast, fit_es) 로 예측한다. step=horizon 이면 롤링 없이 한 번에 예측한다.
- 차분 종류 DIFF_KINDS: level, d1, D7(일별 계절), D12(월별 계절). 예측 후 원래 척도로 되돌린다.
- 일별·주별 함수(make_daily_exog, to_weekly 등)와 기본값(nt.DAILY_*)은 이전 일별 분석과의 호환을 위해 남겨 둔다.

주의: *_phase_eda 열은 EDA 전용이다. 이 모듈의 외생변수 함수는 이 열을 쓰지 않는다.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import nhis_ts as nt

WEEK_RULE = "W-SUN"          # 월요일~일요일 한 주, 날짜 라벨은 일요일
DIFF_KINDS = ("level", "d1", "D7", "D12")   # D<s>: 계절 차분 (일별 s=7, 월별 s=12)


# ---------------------------------------------------------------------------
# 1. 외생변수와 주별 집계
# ---------------------------------------------------------------------------
def make_daily_exog(df_ts: pd.DataFrame, use_covid: bool = True, fourier_k: int = nt.FOURIER_K,
                    dow: bool = True) -> pd.DataFrame:
    """VARX 용 일별 외생변수: 공통 make_exog + 요일 더미(월요일 기준, 6개).

    VAR 은 계절 차분 항이 없으므로 요일 효과를 더미로 넣는다.
    """
    X = nt.make_exog(df_ts, use_covid=use_covid, fourier_k=fourier_k)
    if dow:
        d = pd.get_dummies(df_ts["day_of_week"], prefix="dow", drop_first=True).astype(float)
        X = X.join(d)
    return X


def full_weeks(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """7일이 모두 있는 주(월~일)의 일요일 날짜."""
    cnt = pd.Series(1, index=index).resample(WEEK_RULE).size()
    return cnt.index[cnt == 7]


def to_weekly(obj, how: str = "sum"):
    """일별 Series/DataFrame 을 월~일 주 단위로 집계. 7일이 안 되는 앞뒤 주는 버린다."""
    weeks = full_weeks(obj.index)
    out = getattr(obj.resample(WEEK_RULE), how)()
    return out.loc[weeks]


def make_weekly_exog(df_ts: pd.DataFrame, use_covid: bool = True, fourier_k: int = 2) -> pd.DataFrame:
    """VARMAX 용 주별 외생변수 (모두 미리 알 수 있는 달력 정보).

    - hol_weekday : 그 주의 평일 공휴일 수 (설·추석 연휴 주는 2~3)
    - covid       : 그 주에서 방역기간이 차지하는 비율
    - sin/cos     : 연간 푸리에 (주 중앙 목요일 기준)
    """
    X = nt.make_exog(df_ts, use_covid=use_covid, fourier_k=0)
    W = pd.DataFrame({"hol_weekday": to_weekly(X["hol_weekday"], "sum")})
    if use_covid:
        W["covid"] = to_weekly(X["covid"], "mean")
    t = ((W.index - pd.Timedelta(days=3)) - pd.Timestamp(nt.START)).days.values
    for k in range(1, fourier_k + 1):
        W[f"sin{k}"] = np.sin(2 * np.pi * k * t / nt.YEAR)
        W[f"cos{k}"] = np.cos(2 * np.pi * k * t / nt.YEAR)
    return W.astype(float)


def week_mask(weekly_index: pd.DatetimeIndex, start: str, end: str) -> np.ndarray:
    """주(월~일) 7일이 모두 [start, end] 안에 있는 주만 True."""
    monday = weekly_index - pd.Timedelta(days=6)
    return np.asarray((monday >= pd.Timestamp(start)) & (weekly_index <= pd.Timestamp(end)))


def split_weekly(obj):
    """주별 자료를 (학습, 검증, 테스트) 로 나눈다. 7일이 모두 한 구간 안에 있는 주만 쓴다.

    구간 경계에 걸친 주(예: 2022-08-29~09-04)는 어느 구간의 학습·평가에도 넣지 않는다.
    → 학습에 검증·테스트 날짜가 섞이지 않고, 일별 모형과 같은 날짜로 평가할 수 있다.
    (롤링 예측 경로에서는 이미 관측된 과거로서 상태 갱신에만 쓰인다.)
    """
    parts = tuple(obj.loc[week_mask(obj.index, a, b)] for a, b in nt.SPLIT.values())
    if any(len(p) == 0 for p in parts):
        raise ValueError("주별 분할 구간이 비어 있음")
    return parts


def week_aligned_index(day_index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """구간 안에서 월~일 7일이 모두 들어 있는 날짜만 남긴다 (주별 합산 비교용)."""
    sundays = day_index + pd.to_timedelta(6 - day_index.dayofweek, unit="D")
    return day_index[sundays.isin(full_weeks(day_index))]


# ---------------------------------------------------------------------------
# 2. 차분과 역변환
# ---------------------------------------------------------------------------
def _seasonal_lag(kind: str) -> int:
    """'D7' → 7, 'D12' → 12. 그 밖의 kind 는 0."""
    return int(kind[1:]) if kind.startswith("D") and kind[1:].isdigit() else 0


def transform(Z: pd.DataFrame, kind: str) -> pd.DataFrame:
    """level(그대로), d1(1차 차분), D7·D12(계절 차분 7일·12개월)."""
    if kind not in DIFF_KINDS:
        raise ValueError(f"kind 는 {DIFF_KINDS} 중 하나: {kind!r}")
    if kind == "level":
        return Z.copy()
    if kind == "d1":
        return Z.diff()
    return Z.diff(_seasonal_lag(kind))


def _invert(path_w: np.ndarray, hist_z: np.ndarray, kind: str) -> np.ndarray:
    """차분 척도 예측 경로(h×k)를 원 척도(h×k)로 되돌린다. hist_z 는 원점까지의 실제값.

    계절 차분 D<s> 에서 h > s 이면 s 기간 전 값이 이미 예측값이므로 앞에서 만든 예측을 이어 쓴다.
    """
    if kind == "level":
        return path_w
    lag = _seasonal_lag(kind) or 1
    if len(hist_z) < lag:
        raise ValueError(f"역변환에 필요한 과거 {lag}개 값이 부족함")
    buf = list(hist_z[-lag:])
    out = []
    for w in path_w:
        z = buf[-lag] + w
        buf.append(z)
        out.append(z)
    return np.asarray(out)


# ---------------------------------------------------------------------------
# 3. VAR / VARX 롤링 예측 (파라미터 고정)
# ---------------------------------------------------------------------------
def fit_var(W_train: pd.DataFrame, p: int, X_train: pd.DataFrame | None = None, trend: str = "c"):
    """VAR(p) OLS 적합. 차분 결과의 앞쪽 결측은 버린다."""
    from statsmodels.tsa.api import VAR

    W_train = W_train.dropna()
    X = X_train.loc[W_train.index] if X_train is not None else None
    return VAR(W_train, exog=X).fit(p, trend=trend)


def var_rolling_forecast(res, Z_full: pd.DataFrame, eval_index: pd.DatetimeIndex, kind: str = "level",
                         X_full: pd.DataFrame | None = None, horizon: int = nt.DAILY_HORIZON,
                         step: int = nt.DAILY_STEP, alpha: float | None = None):
    """학습 파라미터를 고정한 VAR 로 eval_index 구간을 h일 앞 롤링 예측한다.

    원점 t 마다 t 까지의 '실제' 값만 써서 다음 horizon 일을 예측하고 step 일 이동한다.
    반환: {"pred": DataFrame, "lower": ..., "upper": ...} (모델 척도, 예: log1p)
    구간은 level 과 계절 차분(horizon ≤ s) 에서만 정확히 계산된다. 그 밖(d1, h > s)은 NaN.
    시간 복잡도: 원점 R=n/step 개 × O(h·p·k²) → O(n·p·k²/step·h)
    """
    pos = Z_full.index.get_indexer(eval_index)
    if (pos < 0).any() or not (np.diff(pos) == 1).all():
        raise ValueError("eval_index 는 Z_full 안의 연속 날짜여야 합니다")
    W_full = transform(Z_full, kind)
    p, cols = res.k_ar, list(Z_full.columns)
    preds, lows, ups = [], [], []
    for s in range(0, len(pos), step):
        e = min(s + horizon, len(pos))
        t = pos[s]                       # 예측 첫날 위치. 원점은 t-1
        hist_w = W_full.iloc[t - p:t].values
        if np.isnan(hist_w).any():
            raise ValueError("VAR 초기값에 결측이 있음 (차분 초기 구간)")
        xf = X_full.iloc[t:t + (e - s)].values if X_full is not None else None
        if alpha is None:
            path = res.forecast(hist_w, steps=e - s, exog_future=xf)
            lo = hi = np.full_like(path, np.nan)
        else:
            path, lo, hi = res.forecast_interval(hist_w, steps=e - s, alpha=alpha, exog_future=xf)
        hist_z = Z_full.iloc[:t].values
        z_path = _invert(path, hist_z, kind)
        lag = _seasonal_lag(kind)
        z_lo, z_hi = np.full_like(path, np.nan), np.full_like(path, np.nan)
        if kind == "level":
            z_lo, z_hi = lo, hi
        elif lag:                                   # s 기간 이내만 정확 (그 뒤는 예측값을 더하므로 구간이 아님)
            n_ok = min(lag, e - s)
            z_lo[:n_ok] = _invert(lo[:n_ok], hist_z, kind)
            z_hi[:n_ok] = _invert(hi[:n_ok], hist_z, kind)
        keep = min(step, e - s)
        idx = Z_full.index[t:t + keep]
        preds.append(pd.DataFrame(z_path[:keep], index=idx, columns=cols))
        lows.append(pd.DataFrame(z_lo[:keep], index=idx, columns=cols))
        ups.append(pd.DataFrame(z_hi[:keep], index=idx, columns=cols))
    out = {"pred": pd.concat(preds), "lower": pd.concat(lows), "upper": pd.concat(ups)}
    assert out["pred"].index.equals(eval_index), "예측 날짜와 평가 날짜 불일치"
    return out


# ---------------------------------------------------------------------------
# 4. VARMA / VARMAX (상태공간 MLE)
# ---------------------------------------------------------------------------
class Standardizer:
    """학습 구간 평균·표준편차로 표준화. VARMAX 최적화 수렴을 돕는다 (평가 구간 정보 미사용)."""

    def __init__(self, train: pd.DataFrame):
        self.mu, self.sd = train.mean(), train.std()

    def fwd(self, Z):
        return (Z - self.mu) / self.sd

    def inv(self, S):
        return S * self.sd + self.mu

    def inv_scale(self, S):          # 구간 폭처럼 평균 이동이 없는 양
        return S * self.sd


class VarmaxFitError(RuntimeError):
    """모든 최적화 시도가 수치 오류로 실패했을 때."""


_NUMERIC_ERRORS = (np.linalg.LinAlgError, ValueError, FloatingPointError, OverflowError)


def _try_fit(model, **kw):
    """한 번의 최적화. 수치 오류(예: 비정상 영역 근처에서 Lyapunov 방정식의
    Schur 분해 실패)나 유한하지 않은 우도는 None 으로 돌려준다."""
    try:
        res = model.fit(disp=False, **kw)
    except _NUMERIC_ERRORS:
        return None
    if not np.isfinite(res.llf):
        return None
    return res


def fit_varmax(S_train: pd.DataFrame, order: tuple, X_train: pd.DataFrame | None = None,
               trend: str = "c", maxiter: int = 1000, start_params=None, ma_warm_start: bool = True):
    """VARMAX MLE 를 여러 최적화 경로로 시도하고 가장 좋은 해를 고른다.

    시도 순서 (수치 오류가 나면 그 시도만 건너뛴다)
      1) L-BFGS (start_params 가 있으면 거기서, 없으면 statsmodels 기본 시작값)
      2) 1) 이 수렴 판정을 못 받았으면 그 해에서 Powell
      3) 1)·2) 가 모두 수치 오류였으면 Powell 을 기본 시작값에서, 이어서 Nelder–Mead
      4) MA 항이 있고(q>0) ma_warm_start 이면, 같은 p 의 VARMAX(p,0) 해에 MA 계수 0 을 붙인
         시작값에서 L-BFGS(필요하면 Powell) 를 한 번 더 시도한다 (다봉 우도에서 버전별로
         다른 국소해에 빠지는 것을 줄이기 위함)
    반환: (결과, 수렴여부, 사용한 최적화 방법). 모든 시도가 실패하면 VarmaxFitError.

    VARMA 계열은 식별 문제 때문에 우도 곡면이 평평해 수렴 판정이 자주 실패하고,
    최적화가 정상성 경계 가까이 가면 초기 공분산(이산 Lyapunov 방정식) 계산이
    'Schur decomposition solver error' 로 실패할 수 있다. 라이브러리·BLAS 버전에 따라
    발생 여부가 달라서, 예외를 잡고 다른 경로로 다시 시도한다.
    """
    from statsmodels.tsa.statespace.varmax import VARMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = VARMAX(S_train, exog=X_train, order=order, trend=trend)
        tried = []
        best, method = _try_fit(model, start_params=start_params, maxiter=maxiter), "lbfgs"
        tried.append(("lbfgs", best))
        if best is not None and not best.mle_retvals.get("converged", False):
            r = _try_fit(model, start_params=best.params, method="powell", maxiter=maxiter * 5)
            tried.append(("lbfgs→powell", r))
        if best is None:
            for meth in ("powell", "nm"):
                r = _try_fit(model, start_params=start_params, method=meth, maxiter=maxiter * 5)
                tried.append((meth, r))
                if r is not None and r.mle_retvals.get("converged", False):
                    break
        if ma_warm_start and order[1] > 0 and start_params is None:
            sp = _ma_warm_start(model, S_train, order, X_train, trend, maxiter)
            if sp is not None:
                r = _try_fit(model, start_params=sp, maxiter=maxiter)
                tag = "warm"
                if r is not None and not r.mle_retvals.get("converged", False):
                    r2 = _try_fit(model, start_params=r.params, method="powell", maxiter=maxiter * 5)
                    if r2 is not None and r2.llf >= r.llf:
                        r, tag = r2, "warm→powell"
                tried.append((tag, r))
        ok = [(m, r) for m, r in tried if r is not None]
        if not ok:
            raise VarmaxFitError(f"VARMAX{order} 의 모든 최적화 시도가 수치 오류로 실패")
        # 수렴한 해를 먼저, 그 안에서 로그우도가 큰 해
        method, best = max(ok, key=lambda t: (bool(t[1].mle_retvals.get("converged", False)), t[1].llf))
    return best, bool(best.mle_retvals.get("converged", False)), method


def _ma_warm_start(model, S_train, order, X_train, trend, maxiter):
    """VARMAX(p,0) 해를 이름으로 옮기고 MA 계수는 0 으로 둔 시작값. 실패하면 None."""
    try:
        base, _, _ = fit_varmax(S_train, (order[0], 0), X_train, trend=trend, maxiter=maxiter,
                                ma_warm_start=False)
    except VarmaxFitError:
        return None
    sp = pd.Series(np.asarray(model.start_params, dtype=float), index=model.param_names)
    for name in sp.index:
        if name in base.params.index:
            sp[name] = base.params[name]
        elif name.startswith("L") and ".e(" in name:
            sp[name] = 0.0
    return sp.values


def statespace_rolling_forecast(res, S_eval: pd.DataFrame, X_eval: pd.DataFrame | None = None,
                                horizon: int = 1, step: int = 1, alpha: float | None = None):
    """다변량 상태공간 모형(VARMAX) 롤링 예측. 파라미터 고정, extend 로 실제값만 갱신.

    S_eval 은 학습 마지막 시점 바로 다음부터 이어지는 연속 구간이어야 한다
    (경계 주를 포함해 넘기고, 점수는 평가 주만 골라 계산한다).
    시간 복잡도: 원점 R 개 × O(k_state²) 필터 갱신 → O(R·k_state²)
    """
    last = pd.Timestamp(res.model.data.row_labels[-1])
    freq = S_eval.index.freq or (pd.infer_freq(S_eval.index) if len(S_eval) >= 3 else None)
    if freq is not None and last + pd.tseries.frequencies.to_offset(freq) != S_eval.index[0]:
        raise ValueError("S_eval 이 학습 구간 바로 다음 시점부터 시작하지 않음")
    preds, lows, ups = [], [], []
    cur, n = res, len(S_eval)
    use_x = cur.model.exog is not None
    warnings.filterwarnings("ignore", message="Estimation of VARMA")
    for s in range(0, n, step):
        e = min(s + horizon, n)
        keep = min(step, e - s)
        fc = cur.get_forecast(steps=e - s, exog=X_eval.iloc[s:e] if use_x else None)
        idx = S_eval.index[s:s + keep]
        preds.append(pd.DataFrame(np.asarray(fc.predicted_mean)[:keep], index=idx, columns=S_eval.columns))
        if alpha is not None:
            ci = np.asarray(fc.conf_int(alpha=alpha))
            k = S_eval.shape[1]
            lows.append(pd.DataFrame(ci[:keep, :k], index=idx, columns=S_eval.columns))
            ups.append(pd.DataFrame(ci[:keep, k:], index=idx, columns=S_eval.columns))
        if s + step >= n:        # 마지막 원점: 실제값을 붙일 필요 없음 (상수 외생 열로 새 모형을 만들지 않음)
            break
        cur = cur.extend(S_eval.iloc[s:s + keep], exog=X_eval.iloc[s:s + keep] if use_x else None)
    out = {"pred": pd.concat(preds)}
    if alpha is not None:
        out["lower"], out["upper"] = pd.concat(lows), pd.concat(ups)
    assert out["pred"].index.equals(S_eval.index)
    return out


# ---------------------------------------------------------------------------
# 5. SES / HWES 롤링 예측
# ---------------------------------------------------------------------------
def fit_es(z_train: pd.Series, kind: str, seasonal_periods: int = 7, damped: bool = True,
           trend: bool = True):
    """kind='SES'  : 단순 지수평활 (수준만)
       kind='HWES' : Holt-Winters 가법 (감쇠 추세 + 가법 계절, 기본 주기 7, 월별은 12)
                     trend=False 면 추세 없이 수준 + 계절만
    log1p 척도에서 가법 계절 = 원 척도에서 승법 계절."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "SES":
            return SimpleExpSmoothing(z_train, initialization_method="estimated").fit()
        if kind == "HWES":
            return ExponentialSmoothing(z_train, trend="add" if trend else None,
                                        damped_trend=damped and trend, seasonal="add",
                                        seasonal_periods=seasonal_periods,
                                        initialization_method="estimated").fit()
    raise ValueError("kind 는 'SES' 또는 'HWES'")


def _es_known(res, z):
    """학습 결과의 평활계수·초기상태를 고정한 채 z 전체를 필터링한 결과."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    m = res.model
    p = res.params
    kw = dict(trend=m.trend, damped_trend=m.damped_trend, seasonal=m.seasonal,
              seasonal_periods=m.seasonal_periods, initialization_method="known",
              initial_level=p["initial_level"])
    if m.trend:
        kw["initial_trend"] = p["initial_trend"]
    if m.seasonal:
        kw["initial_seasonal"] = p["initial_seasons"]
    fit_kw = {k: p[k] for k in ("smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend")
              if k in p and p[k] is not None and not (isinstance(p[k], float) and np.isnan(p[k]))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ExponentialSmoothing(z, **kw).fit(optimized=False, **fit_kw)


def es_rolling_forecast(res, z_full: pd.Series, eval_index: pd.DatetimeIndex,
                        horizon: int = nt.DAILY_HORIZON, step: int = nt.DAILY_STEP) -> pd.Series:
    """지수평활 롤링 예측. 원점마다 '원점까지의 실제값' 만으로 상태를 갱신하고 h일 예측.

    파라미터(평활계수, 초기상태)는 학습 구간 추정값으로 고정한다.
    시간 복잡도: 원점 R 개 × O(n) 필터 → O(R·n). 일별 1년 평가에서 R≈53.
    """
    pos = z_full.index.get_indexer(eval_index)
    if (pos < 0).any() or not (np.diff(pos) == 1).all():
        raise ValueError("eval_index 는 z_full 안의 연속 날짜여야 합니다")
    start = z_full.index.get_loc(res.model.data.row_labels[0])
    out = []
    for s in range(0, len(pos), step):
        e = min(s + horizon, len(pos))
        t = pos[s]
        r = _es_known(res, z_full.iloc[start:t])
        f = np.asarray(r.forecast(e - s))
        keep = min(step, e - s)
        out.append(pd.Series(f[:keep], index=z_full.index[t:t + keep]))
    pred = pd.concat(out)
    assert pred.index.equals(eval_index)
    return pred


# ---------------------------------------------------------------------------
# 6. 평가 도우미
# ---------------------------------------------------------------------------
def drop_constant_cols(X_fit: pd.DataFrame | None, *others):
    """적합 구간에서 값이 변하지 않는 외생변수 열을 뺀다 (예: 2019년 원점 학습 구간의 covid=0).

    상수 열은 절편과 완전 공선이라 OLS·MLE 추정이 불가능하다. 같은 열을 others 에서도 뺀다.
    """
    if X_fit is None:
        return (None, *[None for _ in others])
    keep = X_fit.columns[X_fit.nunique() > 1]
    return (X_fit[keep], *[o[keep] if o is not None else None for o in others])


def metrics_table(Y_true: pd.DataFrame, Y_pred: pd.DataFrame, Y_train: pd.DataFrame,
                  model: str, m: int = nt.DAILY_SEASON) -> pd.DataFrame:
    """질환별 nt.metrics 를 한 표로. 행 = (모형, 질환). 월별은 m=nt.SEASON(12) 을 넘긴다."""
    rows = []
    for c in Y_true.columns:
        d = nt.metrics(Y_true[c], Y_pred[c], Y_train[c], m=m)
        rows.append({"모형": model, "질환": c.replace("진료건수", ""), **d})
    return pd.DataFrame(rows).set_index(["모형", "질환"])


def residual_lb(resid: pd.DataFrame, lags=(7, 14, 28), model_df: int = 0) -> pd.DataFrame:
    """질환별 Ljung–Box p 값 표."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    out = {}
    for c in resid.columns:
        r = resid[c].dropna()
        lb = acorr_ljungbox(r, lags=list(lags), model_df=model_df)
        out[c.replace("진료건수", "")] = lb["lb_pvalue"].values
    return pd.DataFrame(out, index=[f"LB lag{l} p" for l in lags]).T


def policy_exog(x, origin, policy="hold"):
    """원점 이후 방역 상태만 대체한다. 공통 모듈 nt.policy_exog 와 같다 (템플릿과 같은 규칙)."""
    return nt.policy_exog(x, origin, policy)


# ---------------------------------------------------------------------------
# 7. 후보별 정상성 진단 (템플릿 nt.sarimax_diagnostics 와 같은 기준)
# ---------------------------------------------------------------------------
def input_stationarity(W: pd.DataFrame, X: pd.DataFrame | None = None,
                       alpha: float = nt.STATIONARY_ALPHA) -> pd.DataFrame:
    """다변량 후보가 정상이라고 보고 다루는 입력 계열의 ADF·KPSS (계열별).

    W 는 후보의 변환 결과(level 또는 D12) 학습 구간. X 가 있으면 계열마다 상수 + X 로 OLS 회귀한
    잔차(외생 효과를 뺀 계열)를 검정한다. VARX 의 X 계수와 똑같지는 않으므로 근사 진단이다.
    """
    import statsmodels.api as sm

    rows = {}
    for c in W.columns:
        s = W[c].dropna().astype(float)
        if X is not None and X.shape[1]:
            s = sm.OLS(s, sm.add_constant(X.loc[s.index].astype(float), has_constant="add")).fit().resid
        rows[c] = nt.adf_kpss(s, "c", alpha)
    return pd.DataFrame(rows).T


def ar_min_root(res) -> float:
    """VAR(statsmodels VARResults) 또는 VARMAX 상태공간 결과의 AR 특성근 최소 절댓값 (>1 이면 안정).

    VARMAX 는 AR 계수 행렬로 동반행렬을 만들어 고유값 λ 의 역수 1/|λ| 를 근으로 본다. AR 항이 없으면 NaN.
    """
    if hasattr(res, "roots") and hasattr(res, "k_ar"):
        r = np.asarray(res.roots)
        return float(np.abs(r).min()) if r.size else np.nan
    A = getattr(res, "coefficient_matrices_var", None)
    if A is None or len(A) == 0:
        return np.nan
    A = np.asarray(A)
    p, k = A.shape[0], A.shape[1]
    comp = np.zeros((k * p, k * p))
    comp[:k, :] = np.hstack(list(A))
    if p > 1:
        comp[k:, :-k] = np.eye(k * (p - 1))
    lam = np.abs(np.linalg.eigvals(comp)).max()
    return float(1 / lam) if lam > 0 else np.inf


def multivariate_diagnostics(res, W_fit: pd.DataFrame, X_fit: pd.DataFrame | None = None,
                             alpha: float = nt.STATIONARY_ALPHA) -> dict:
    """VAR·VARX·VARMA·VARMAX 후보 하나의 정상성 진단.

    정상성 통과 = 입력 계열 4개 모두 ADF·KPSS 정상 (input_stationarity) 그리고 AR 특성근 모두 단위원 밖.
    잔차 Ljung–Box(12) 최소 p 는 남은 자기상관 표시용이다.
    """
    st = input_stationarity(W_fit, X_fit, alpha)
    root = ar_min_root(res)
    root_ok = bool(np.isnan(root) or root > 1.0 + 1e-6)
    resid = pd.DataFrame(np.asarray(res.resid), columns=W_fit.columns)
    lb = residual_lb(resid.iloc[1:], (12,))
    return {"입력 정상 계열 수": int(st["정상"].sum()), "AR 최소근": root,
            "LB12 최소 p": float(lb.min().min()), "정상성 통과": bool(st["정상"].all() and root_ok)}
