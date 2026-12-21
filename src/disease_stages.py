"""질병담당 노트북과 서버 명령행에서 공유하는 10단계 분석."""

from __future__ import annotations
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import hashlib
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy.stats import probplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
import disease_review as rv
import eye_backtest

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, GREY = "#183049", "#008879", "#778696"
STEPS = (
    "describe",
    "decompose",
    "split",
    "stationarity",
    "correlation",
    "compare",
    "evaluate",
    "diagnose",
    "summary",
)


def output_root():
    return (
        Path(os.getenv("NHIS_RESULTS") or ROOT / "results" / "disease_review")
        .expanduser()
        .resolve()
    )


def fingerprint(monthly):
    """입력·환경·분석 소스의 비교용 식별값만 기록한다."""
    env = {
        p: version(p) for p in ["numpy", "scipy", "pandas", "statsmodels", "matplotlib"]
    }
    code = hashlib.sha256()
    for mod in [rv, rv.nt, rv.nd, rv.eye, eye_backtest, sys.modules[__name__]]:
        code.update(Path(mod.__file__).read_bytes())
    return dict(
        **env,
        python=sys.version.split()[0],
        sha256=hashlib.sha256(monthly.to_csv().encode()).hexdigest(),
        code_sha256=code.hexdigest(),
    )


def thread_limit():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=1)


class Analysis:
    """한 질환의 실행 상태와 저장 경로. 새 객체마다 독립 폴더를 만든다."""

    def __init__(self, disease, local_csv=None, show=True, folder=None):
        if disease not in rv.OWNERS:
            raise ValueError("등록되지 않은 질환")
        self.disease = disease
        self.show = show
        rv.nt.set_korean_font()
        self.monthly = rv.load(local_csv)
        self.monthly.index.name = "Month"
        self.y = self.monthly[disease + "진료건수"].astype(float)
        self.train = self.y.iloc[:80]
        self.z = np.log1p(self.train).rename("log1p")
        self.out = (
            Path(folder)
            if folder
            else output_root()
            / disease
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        )
        self.out.mkdir(parents=True, exist_ok=False)
        self.save(pd.DataFrame([fingerprint(self.monthly)]), "01_environment")
        print(disease, "월 수", len(self.y), "저장 위치", self.out)

    def save(self, table, name):
        path = self.out / (name + ".csv")
        temp = path.with_suffix(".tmp")
        table.to_csv(temp, encoding="utf-8-sig")
        temp.replace(path)
        return table

    def figure(self, fig, name):
        try:
            for ax in fig.axes:
                if "진료건수(건)" in ax.get_ylabel():
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e4:,.0f}"))
                    ax.set_ylabel("진료건수(만 건)")
                ax.grid(axis="y", alpha=0.16)
                ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(self.out / (name + ".png"), dpi=160, bbox_inches="tight")
            if self.show:
                plt.show()
        finally:
            plt.close(fig)

    def describe(self):
        """02. 학습 구간의 진료건수와 월별 평균."""
        eda = self.train.groupby(self.train.index.month).agg(
            ["mean", "median", "min", "max", "count"]
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
        axes[0].plot(self.train.index, self.train, color=BLUE)
        axes[0].set(title=f"{self.disease} 월별 진료건수 · 학습 80개월", ylabel="진료건수(건)")
        axes[1].bar(eda.index, eda["mean"], color=TEAL)
        axes[1].set(
            title="월별 평균 진료건수", xlabel="월", ylabel="진료건수(건)", xticks=eda.index
        )
        self.figure(fig, "02_eda")
        return self.save(eda, "02_month")

    def decompose(self):
        """03. 강건 STL 분해."""
        stl = STL(self.z, period=12, robust=True).fit()
        fig = stl.plot()
        labels = ["log1p 진료건수", "추세", "계절", "나머지"]
        for ax, label in zip(fig.axes, labels):
            ax.set_ylabel(label)
            ax.set_title("")
        fig.suptitle(f"{self.disease} 강건 STL 분해 · 학습 80개월, 주기 12")
        self.figure(fig, "03_stl")
        return self.save(
            pd.concat([stl.trend, stl.seasonal, stl.resid], axis=1), "03_components"
        )

    def split(self):
        """04. 24개월 고정 예측창."""
        idx = self.y.index
        rows = [
            dict(
                학습=n,
                원점=idx[n - 1],
                시작=idx[n],
                종료=idx[n + 23],
                용도="검증" if n < 104 else "기존 테스트",
            )
            for n in (*rv.ORIGINS, 104)
        ]
        return self.save(pd.DataFrame(rows), "04_split")

    def stationarity(self):
        """05. 외생효과 조정 전 로그 계열과 차분 비교."""
        return self.save(rv.nt.stationarity_table(self.z), "05_stationarity")

    def correlation(self):
        """06. 학습 자료에서만 자기상관과 편자기상관을 확인한다."""
        fig, axes = plt.subplots(4, 2, figsize=(11, 8))
        z = self.z
        for row, (label, series) in enumerate(
            [
                ("원계열", z),
                ("1차 차분", z.diff()),
                ("12개월 차분", z.diff(12)),
                ("1차+12개월 차분", z.diff(12).diff()),
            ]
        ):
            plot_acf(series.dropna(), lags=24, ax=axes[row, 0], title=label + " · 자기상관(ACF)")
            plot_pacf(
                series.dropna(),
                lags=24,
                method="ywm",
                ax=axes[row, 1],
                title=label + " · 편자기상관(PACF)",
            )
        self.figure(fig, "06_acf_pacf")

    def compare(self):
        """07. 검증·진단으로 후보를 고정한다. 눈병 중첩 비교는 선정과 분리한다."""
        catalog = pd.DataFrame([asdict(s) for s in rv.specs(self.disease)]).set_index(
            "name"
        )
        catalog.loc[catalog.kind != "SARIMAX", ["order", "season"]] = None
        catalog.loc[catalog.kind.isin(["HW", "naive"]), "design"] = "none"
        self.save(catalog, "07_specs")
        with thread_limit():
            self.cv = rv.compare(self.disease, self.monthly.iloc[:104])
            self.table, self.diag, self.fits, self.winner = rv.freeze(
                self.disease, self.y.iloc[:104], self.monthly[rv.CAL], self.cv
            )
        self.save(self.cv, "07_origins")
        self.save(self.table, "07_selection")
        if self.disease == "눈병":
            outer, inner, paths = eye_backtest.backtest(self.y.iloc[:104])
            self.save(inner, "07_eye_inner")
            self.save(paths, "07_eye_paths")
            self.save(outer, "07_eye_outer")
            self.eye = outer[outer.기간 == "전체"].copy()
            ref = self.cv[self.cv.모형 == rv.REF].set_index("원점").MASE
            self.eye["12번 고정"] = self.eye.원점.map(ref)
            self.save(self.eye, "07_eye_compare")
        print("평가 전 고정한 후보", self.winner)
        return self.table

    def evaluate(self):
        """08. 평가 시점의 고정 예측과 기준 모형을 함께 제시한다."""
        self.scores, paths = rv.evaluate(self.disease, self.y, self.fits, self.winner)
        self.save(self.scores, "08_metrics")
        self.save(paths, "08_forecast")
        bridge, self.status = rv.optional_bridge(
            self.disease,
            self.cv,
            self.scores,
            self.winner,
            os.getenv("NHIS_REFERENCE12"),
        )
        print("12번 대조", self.status)
        with thread_limit():
            self.rolling = rv.rolling_test(
                self.disease, self.y, self.monthly[rv.CAL], self.winner
            )
        self.save(self.rolling, "08_test_rolling")
        if bridge is not None:
            self.save(bridge, "08_vs12")
        fig, ax = plt.subplots(figsize=(11, 3.8))
        for key, label, color in [
            ("실제", "실제", BLUE),
            (rv.BASE, "전년동월", GREY),
            (self.winner, "채택 모형", TEAL),
        ]:
            if key:
                ax.plot(paths.index, paths[key], label=label, color=color, lw=2)
        if self.winner:
            ax.fill_between(
                paths.index,
                paths.하한,
                paths.상한,
                color=TEAL,
                alpha=0.13,
                label="95% 예측구간",
            )
        ax.axvline(paths.index[12], color=GREY, ls=":", lw=1)
        ax.set(
            ylabel="진료건수(건)",
            title=f"{self.disease} 24개월 고정 예측 · 2022.09~2024.08 (점선: 1년 차 끝)",
        )
        ax.legend(ncol=4, fontsize=9)
        self.figure(fig, "08_paths")
        return self.scores

    def diagnose(self):
        """09. A는 공통 판정. 나머지 진단은 민감도 비교용이다."""
        self.save(self.diag, "09_diagnostics")
        details = [
            rv.sensitivity(obj[0]).assign(모형=name)
            for name, (_, obj) in self.fits.items()
            if obj is not None
        ]
        self.methods = (
            pd.concat(details, ignore_index=True) if details else pd.DataFrame()
        )
        if details:
            self.save(self.methods, "09_sensitivity")
        if self.winner:
            fit = self.fits[self.winner][1][0]
            residual = fit.resid.iloc[13:]
            self.save(fit.params.to_frame("estimate"), "09_params")
            self.save(residual.to_frame("raw"), "09_residual")
            fig, axes = plt.subplots(1, 3, figsize=(12, 3))
            axes[0].plot(residual.index, residual, color=BLUE)
            axes[0].set_title("잔차 (초기 13개월 제외)")
            plot_acf(residual, lags=24, ax=axes[1], title="잔차 자기상관(ACF)")
            probplot(residual, plot=axes[2])
            axes[2].set(title="정규 Q-Q 그림", xlabel="이론 분위수", ylabel="잔차 분위수")
            self.figure(fig, "09_residual")
        return self.diag

    def summary(self):
        """10. 통계 적격과 운영 교체 결정을 구분한다."""
        result = rv.assess(
            self.disease, self.table, self.diag, self.scores, self.winner
        )
        result["12번 대조"] = self.status
        if self.winner:
            result["첫해기준대비차이"] = result["첫해"] - result["기준첫해"]
            result["둘째해기준대비차이"] = result["둘째해"] - result["기준둘째해"]
        return self.save(pd.DataFrame([result]), "10_summary")
