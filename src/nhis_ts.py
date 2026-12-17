"""5차 팀프로젝트 공통 시계열 분석 모듈 (NHIS 전국 일별 진료건수).

네 명의 질환 담당자가 같은 분할, 같은 지표, 같은 비교 기준으로 결과를 내도록
공통 상수와 함수를 한곳에 모았다. 노트북에서는 DISEASE 값만 바꿔서 쓴다.

주의: *_phase_eda 열은 전체 기간(테스트 포함)으로 만든 변수라 EDA 전용이다.
      예측 모델의 입력(exog)에 넣으면 데이터 누수가 생긴다.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. 공통 상수 (팀 합의 대상: 바꾸면 네 명 모두 같이 바꾼다)
# ---------------------------------------------------------------------------
NHIS_MODULE = "/usr/local/share/p3/nhis.py"   # 공용 서버 조회 모듈
EXPECTED_SHAPE = (3896, 24)
START, END = "2014-01-01", "2024-08-31"

DISEASES = {
    "감기":   {"col": "감기진료건수",   "phase": "cold_phase_eda",       "slug": "cold"},
    "눈병":   {"col": "눈병진료건수",   "phase": "eye_phase_eda",        "slug": "eye"},
    "천식":   {"col": "천식진료건수",   "phase": "asthma_phase_eda",     "slug": "asthma"},
    "피부염": {"col": "피부염진료건수", "phase": "dermatitis_phase_eda", "slug": "dermatitis"},
}
TARGET_COLS = [v["col"] for v in DISEASES.values()]
PHASE_COLS = [v["phase"] for v in DISEASES.values()]

# 추천 분할: 테스트는 마지막 1년(모든 계절 포함), 검증은 그 직전 1년
SPLIT = {
    "train": ("2014-01-01", "2022-08-31"),
    "valid": ("2022-09-01", "2023-08-31"),
    "test":  ("2023-09-01", "2024-08-31"),
}
HORIZON = 7        # 한 번에 7일 앞까지 예측
STEP = 7           # 예측 원점을 7일씩 이동 (주 1회 예측 갱신)
SEASON = 7         # 주간 계절 주기
FOURIER_K = 3      # 연간 계절성 푸리에 항 개수 (sin/cos 각 K개)
YEAR = 365.25

# 코로나19 방역 기간 더미: 데이터로 추정한 phase_eda 와 달리 정책 일자로 미리 정한 값이라
# 미래 관측을 쓰지 않는다. (위기경보 '심각' 2020-02-23 ~ 사회적 거리두기 해제 2022-04-18)
COVID_PERIOD = ("2020-02-23", "2022-04-17")

DATE_COL = "날짜"


REQUIRED_PACKAGES = {
    "pandas": "2.0", "numpy": "1.24", "matplotlib": "3.7",
    "seaborn": "0.12", "scipy": "1.10", "statsmodels": "0.14",
}


def check_environment(strict: bool = True) -> pd.DataFrame:
    """필수 라이브러리 설치 여부와 최소 버전을 확인한 표를 돌려준다.

    공용 Jupyter 커널은 외부망이 막혀 pip 설치가 안 되므로, 부족하면 팀장에게 설치를 요청한다.
    strict=True 이면 문제가 있을 때 ImportError 를 낸다.
    """
    import importlib

    rows = []
    for name, minimum in REQUIRED_PACKAGES.items():
        try:
            ver = importlib.import_module(name).__version__
            ok = _version_tuple(ver) >= _version_tuple(minimum)
        except ImportError:
            ver, ok = "없음", False
        rows.append({"패키지": name, "설치 버전": ver, "최소 버전": minimum, "통과": ok})
    table = pd.DataFrame(rows).set_index("패키지")
    if strict and not table["통과"].all():
        bad = table.index[~table["통과"]].tolist()
        raise ImportError(f"라이브러리 없음 또는 버전 부족: {bad} → 팀장에게 서버 설치 요청")
    return table


def _version_tuple(v: str) -> tuple:
    out = []
    import re

    for part in v.split(".")[:3]:
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    return tuple(out)


# ---------------------------------------------------------------------------
# 2. 로딩과 검증
# ---------------------------------------------------------------------------
def load_csv(path: str) -> pd.DataFrame:
    """서버 밖(로컬, Colab)에서 NHIS_national_ready.csv 를 읽을 때 사용."""
    return pd.read_csv(path, encoding="utf-8-sig", parse_dates=[DATE_COL])


def validate(df: pd.DataFrame) -> None:
    """공용 데이터가 기대한 모양인지 확인. 문제가 있으면 ValueError."""
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"데이터 크기 {df.shape} != {EXPECTED_SHAPE}")
    missing = [c for c in [DATE_COL, *TARGET_COLS, *PHASE_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"필수 열 없음: {missing}")
    d = _normalize_dates(df[DATE_COL])
    if d.isna().any():
        raise ValueError(f"날짜로 바꿀 수 없는 값 {int(d.isna().sum())}개")
    if d.duplicated().any():
        dup = d[d.duplicated()].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"날짜 중복 {len(dup)}개: {dup[:5]}")
    full = pd.date_range(START, END, freq="D")
    got = pd.DatetimeIndex(d)
    missing, extra = full.difference(got), got.difference(full)
    if len(missing) or len(extra):
        raise ValueError(
            f"날짜 누락 또는 범위 오류: 범위 {got.min().date()} ~ {got.max().date()} ({len(got)}행), "
            f"누락 {len(missing)}개 {[x.date().isoformat() for x in missing[:5]]}, "
            f"범위 밖 {len(extra)}개 {[x.date().isoformat() for x in extra[:5]]}")
    if df.isna().any().any():
        raise ValueError("결측치 존재")
    if (df[TARGET_COLS] < 0).any().any():
        raise ValueError("음수 진료건수 존재")


def _normalize_dates(values) -> pd.Series:
    """문자열·date·datetime64[s/ms/us/ns]·타임존 유무와 관계없이 tz 없는 datetime64[ns] 자정으로 통일.

    pandas 2 이상에서 MySQL 조회 결과가 datetime64[s] 로 오면 date_range(ns) 와 dtype 이 달라
    Series.equals 가 False 가 되는 문제가 있어 비교 전에 반드시 이 함수를 거친다.
    """
    d = pd.to_datetime(pd.Series(values).reset_index(drop=True), errors="coerce")
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    return d.astype("datetime64[ns]").dt.normalize()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """검증 후 날짜 인덱스(일 단위 freq)로 바꾼 복사본을 돌려준다."""
    validate(df)
    out = df.copy()
    out[DATE_COL] = _normalize_dates(out[DATE_COL]).values
    out = out.set_index(DATE_COL).sort_index().asfreq("D")
    return out


def disease_info(name: str) -> dict:
    if name not in DISEASES:
        raise ValueError(f"DISEASE 는 {list(DISEASES)} 중 하나여야 합니다: {name!r}")
    return DISEASES[name]


# ---------------------------------------------------------------------------
# 3. 분할과 외생변수
# ---------------------------------------------------------------------------
def split(obj):
    """Series/DataFrame 을 SPLIT 기준 (train, valid, test) 로 나눈다."""
    parts = tuple(obj.loc[a:b] for a, b in SPLIT.values())
    n = sum(len(p) for p in parts)
    if n != len(obj.loc[SPLIT["train"][0]:SPLIT["test"][1]]):
        raise ValueError("분할 구간이 겹치거나 비어 있음")
    return parts


def make_exog(df_ts: pd.DataFrame, use_covid: bool = True, fourier_k: int = FOURIER_K) -> pd.DataFrame:
    """SARIMAX 외생변수. 모두 예측 시점에 미리 알 수 있는 값만 사용한다.

    - hol_weekday : 평일 공휴일 (주말 공휴일은 주간 계절성이 이미 반영)
    - hol_weekend : 주말과 겹친 공휴일
    - before/after: 공휴일 직전·직후 비공휴일
    - fourier     : 연간 계절성 sin/cos
    - covid       : 정책 일자 기준 방역 기간 더미 (선택)
    """
    idx = df_ts.index
    X = pd.DataFrame(index=idx)
    hol = df_ts["is_holiday"].astype(int)
    wkend = df_ts["is_weekend"].astype(int)
    X["hol_weekday"] = hol * (1 - wkend)
    X["hol_weekend"] = hol * wkend
    X["before_holiday"] = df_ts["is_before_holiday"].astype(int)
    X["after_holiday"] = df_ts["is_after_holiday"].astype(int)
    t = (idx - pd.Timestamp(START)).days.values
    for k in range(1, fourier_k + 1):
        X[f"sin{k}"] = np.sin(2 * np.pi * k * t / YEAR)
        X[f"cos{k}"] = np.cos(2 * np.pi * k * t / YEAR)
    if use_covid:
        a, b = COVID_PERIOD
        X["covid"] = ((idx >= a) & (idx <= b)).astype(int)
    leak = [c for c in X.columns if c.endswith("_phase_eda")]
    assert not leak, f"누수 변수 포함: {leak}"
    return X.astype(float)


# ---------------------------------------------------------------------------
# 4. 변환
# ---------------------------------------------------------------------------
def to_model_scale(y: pd.Series, use_log: bool) -> pd.Series:
    return np.log1p(y) if use_log else y.astype(float)


def from_model_scale(z, use_log: bool):
    return np.expm1(z) if use_log else z


# ---------------------------------------------------------------------------
# 5. 지표와 비교 기준
# ---------------------------------------------------------------------------
def metrics(y_true: pd.Series, y_pred: pd.Series, y_train: pd.Series, m: int = SEASON) -> dict:
    """MAE, RMSE, WAPE(%), MASE.

    MASE 분모는 학습 구간에서 계절 나이브(m일 전 값) 의 평균 절대오차다.
    질환마다 규모가 달라도 비교 가능하며, 1보다 작으면 '전주 같은 요일' 보다 낫다는 뜻.
    MAPE 는 공휴일처럼 값이 매우 작은 날에 폭주하므로 WAPE 를 대신 쓴다.
    """
    y_true, y_pred = y_true.align(y_pred, join="inner")
    if len(y_true) == 0:
        raise ValueError("실제값과 예측값의 날짜가 겹치지 않음")
    err = (y_true - y_pred).astype(float)
    scale = np.mean(np.abs(y_train.values[m:] - y_train.values[:-m]).astype(float))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("MASE 분모가 0 이거나 계산 불가 (학습 구간이 너무 짧거나 값이 일정함)")
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE(%)": float(np.sum(np.abs(err)) / np.sum(np.abs(y_true)) * 100),
        "MASE": float(np.mean(np.abs(err)) / scale),
        "n": int(len(err)),
    }


def seasonal_naive(y_full: pd.Series, index: pd.DatetimeIndex, lag: int = SEASON) -> pd.Series:
    """비교 기준(baseline): 전주 같은 요일 값. 7일 앞 롤링 예측과 정확히 같은 정보만 사용."""
    pred = y_full.shift(lag).reindex(index)
    if pred.isna().any():
        raise ValueError("기준 예측에 필요한 과거 값이 부족함")
    return pred.rename("seasonal_naive")


# ---------------------------------------------------------------------------
# 6. 정상성 검정
# ---------------------------------------------------------------------------
def stationarity_table(z: pd.Series, m: int = SEASON) -> pd.DataFrame:
    """원본·1차 차분·계절 차분·복합 차분에 ADF 와 KPSS 를 적용한 표.

    ADF 귀무가설: 단위근 있음(비정상) → p<0.05 면 정상
    KPSS 귀무가설: 정상 → p<0.05 면 비정상
    """
    from statsmodels.tsa.stattools import adfuller, kpss

    variants = {
        "원본": z,
        "1차 차분 d=1": z.diff(),
        f"계절 차분 D=1(s={m})": z.diff(m),
        f"복합 d=1,D=1": z.diff(m).diff(),
    }
    rows = []
    for name, s in variants.items():
        s = s.dropna()
        adf = adfuller(s, autolag="AIC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # KPSS p값 범위 밖 경고
            kp = kpss(s, regression="c", nlags="auto")
        rows.append({
            "변환": name, "n": len(s), "표준편차": s.std(),
            "ADF 통계량": adf[0], "ADF p": adf[1], "ADF 시차": adf[2],
            "KPSS 통계량": kp[0], "KPSS p": kp[1],
            "판정": _judge(adf[1], kp[1]),
        })
    return pd.DataFrame(rows).set_index("변환")


def _judge(p_adf: float, p_kpss: float) -> str:
    a, k = p_adf < 0.05, p_kpss >= 0.05
    if a and k:
        return "정상 (두 검정 일치)"
    if not a and not k:
        return "비정상 (두 검정 일치)"
    return "추세정상/판정 엇갈림" if not a else "차분정상 의심/판정 엇갈림"


# ---------------------------------------------------------------------------
# 7. 모델 적합과 롤링 예측
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    name: str
    order: tuple
    seasonal_order: tuple = (0, 0, 0, 0)
    use_exog: bool = False
    trend: str | None = None


def fit_sarimax(z: pd.Series, cand: Candidate, exog: pd.DataFrame | None = None, maxiter: int = 200):
    """SARIMAX 적합. 수렴 여부를 함께 돌려준다."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(
        z, exog=exog if cand.use_exog else None,
        order=cand.order, seasonal_order=cand.seasonal_order, trend=cand.trend,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = model.fit(disp=False, maxiter=maxiter)
    converged = bool(res.mle_retvals.get("converged", True)) if res.mle_retvals else True
    if any("converge" in str(x.message).lower() for x in w):
        converged = False
    return res, converged


def rolling_forecast(res, z_eval: pd.Series, exog_eval: pd.DataFrame | None = None,
                     horizon: int = HORIZON, step: int = STEP, alpha: float | None = None):
    """학습한 파라미터를 고정한 채, step 일마다 실제값을 붙이고 horizon 일을 예측한다.

    매 원점에서 재추정하지 않으므로 빠르고, 평가 구간의 정보가 파라미터에 섞이지 않는다.
    시간 복잡도: 원점 수 R = n/step, 원점마다 O(step·k²) 필터 갱신 + O(horizon·k²) 예측
                 (k 는 상태공간 차원) → 전체 O(n·k²).
    alpha 를 주면 (예측값, 하한, 상한) DataFrame 을 돌려준다 (예: alpha=0.05 → 95% 구간).
    """
    preds = []
    cur = res
    use_exog = cur.model.exog is not None
    n = len(z_eval)
    for s in range(0, n, step):
        e = min(s + horizon, n)
        keep = min(step, e - s)
        x_f = exog_eval.iloc[s:e] if use_exog else None
        fc = cur.get_forecast(steps=e - s, exog=x_f)
        if alpha is None:
            part = pd.Series(np.asarray(fc.predicted_mean), index=z_eval.index[s:e])
        else:
            ci = np.asarray(fc.conf_int(alpha=alpha))
            part = pd.DataFrame({"pred": np.asarray(fc.predicted_mean),
                                 "lower": ci[:, 0], "upper": ci[:, 1]}, index=z_eval.index[s:e])
        preds.append(part.iloc[:keep])
        x_o = exog_eval.iloc[s:s + keep] if use_exog else None
        cur = cur.extend(z_eval.iloc[s:s + keep], exog=x_o)
    out = pd.concat(preds)
    assert out.index.equals(z_eval.index), "예측 날짜와 평가 날짜 불일치"
    return out


def compare_candidates(z_train, z_valid, y_train, y_valid, candidates, X_train=None, X_valid=None,
                       use_log=True) -> tuple[pd.DataFrame, dict]:
    """후보 모형을 학습 구간에 적합하고 검증 구간 7일 롤링 예측 지표로 비교."""
    if not candidates:
        raise ValueError("후보 모형 목록이 비어 있음")
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError("후보 모형 이름이 중복됨")
    if any(c.use_exog for c in candidates) and (X_train is None or X_valid is None):
        raise ValueError("use_exog=True 후보가 있는데 X_train/X_valid 가 없음")
    rows, fitted = [], {}
    for c in candidates:
        try:
            res, ok = fit_sarimax(z_train, c, X_train)
            zhat = rolling_forecast(res, z_valid, X_valid if c.use_exog else None)
            yhat = from_model_scale(zhat, use_log)
            m = metrics(y_valid, yhat, y_train)
            rows.append({"모형": c.name, "수렴": ok, "AIC": res.aic, "BIC": res.bic, **m})
            fitted[c.name] = res
        except Exception as ex:  # 한 후보 실패가 전체를 멈추지 않게
            rows.append({"모형": c.name, "수렴": False, "오류": str(ex)[:80]})
    table = pd.DataFrame(rows).set_index("모형")
    return table.sort_values("MASE") if "MASE" in table else table, fitted


# ---------------------------------------------------------------------------
# 8. 잔차 진단
# ---------------------------------------------------------------------------
def residual_tests(res, lags=(7, 14, 28), skip: int = SEASON + 1) -> pd.DataFrame:
    """Ljung–Box(자기상관), Jarque–Bera(정규성) 검정. 차분 초기값 구간은 제외."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from scipy import stats

    r = pd.Series(res.resid).iloc[skip:]
    k = len(res.params) - (res.model.k_exog or 0) - 1  # ARMA 계수 수 (sigma2 제외)
    lb = acorr_ljungbox(r, lags=list(lags), model_df=max(k, 0))
    lb.index = [f"Ljung–Box lag {l}" for l in lags]
    lb = lb.rename(columns={"lb_stat": "통계량", "lb_pvalue": "p"})
    jb = stats.jarque_bera(r)
    lb.loc["Jarque–Bera"] = [jb.statistic, jb.pvalue]
    lb["판정(5%)"] = np.where(lb["p"] < 0.05, "기각", "기각 못함")
    return lb


# ---------------------------------------------------------------------------
# 9. 저장과 그림 설정
# ---------------------------------------------------------------------------
def results_dir(name: str, root: str = "results") -> str:
    path = os.path.join(root, disease_info(name)["slug"])
    os.makedirs(path, exist_ok=True)
    return path


def save_table(df: pd.DataFrame, name: str, fname: str, root: str = "results") -> str:
    path = os.path.join(results_dir(name, root), fname)
    df.to_csv(path, encoding="utf-8-sig")
    return path


def save_fig(fig, name: str, fname: str, root: str = "results", dpi: int = 150) -> str:
    path = os.path.join(results_dir(name, root), fname)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def set_korean_font() -> str | None:
    """설치된 한글 폰트를 찾아 matplotlib 기본 폰트로 지정."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ["NanumGothic", "NanumBarunGothic", "Malgun Gothic", "AppleGothic",
                 "Noto Sans CJK KR", "NanumSquareRound"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    warnings.warn("한글 폰트를 찾지 못했습니다. 그래프 한글이 깨질 수 있습니다 "
                  "(서버: sudo apt install fonts-nanum 후 커널 재시작).")
    return None
