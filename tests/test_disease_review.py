"""서버 계정이나 원본 일별 데이터 없이 실행하는 회귀 테스트."""

import unittest
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import disease_review as rv
import numpy as np
import pandas as pd


class Checks(unittest.TestCase):
    def setUp(self):
        self.idx = pd.date_range("2014-01", periods=128, freq="MS")
        self.y = pd.Series(np.arange(128) + 10.0, index=self.idx)
        self.cal = pd.DataFrame(
            dict(
                n_days=self.idx.days_in_month,
                n_clinic_days=23 + np.arange(128) % 4,
                covid_days=np.where(np.arange(128) >= 74, self.idx.days_in_month, 0),
            ),
            index=self.idx,
        )

    def test_hold_invariant(self):
        for d in rv.OWNERS:
            for spec in rv.specs(d):
                for n in [56, 68, 80, 104]:
                    a = self.cal.iloc[: n + 24].copy()
                    b = a.copy()
                    b.loc[b.index[n:], "covid_days"] = (
                        b.n_days.iloc[n:] - b.covid_days.iloc[n:]
                    )
                    c = rv.nt.Candidate(spec.name, spec.order, spec.season, True)
                    left = rv.features(spec, a, n, c)
                    right = rv.features(spec, b, n, c)
                    pd.testing.assert_frame_equal(left, right)
                    if n < 74:
                        self.assertNotIn("covid", left)
                    if "workdays" in left:
                        np.testing.assert_array_equal(
                            left.workdays, a.n_clinic_days - 25
                        )

    def test_repeated_year(self):
        p = rv.seasonal_naive_forecast(self.y[:104], self.idx[104:])
        np.testing.assert_array_equal(p, np.tile(self.y[92:104], 2))

    def test_horizon_scale(self):
        for n in (56, 68, 80, 104):
            for h in (12, 24):
                a = self.y[n : n + h]
                self.assertEqual(rv.score(self.y[:n], a, a + 12)["MASE"], 1)

    def test_zero_scale(self):
        with self.assertRaises(ValueError):
            rv.score(self.y[:80] * 0, self.y[80:], self.y[80:])

    def test_date_mismatch(self):
        with self.assertRaises(ValueError):
            rv.score(self.y[:80], self.y[80:104], self.y[81:105])

    def test_partial_cv(self):
        cv = pd.DataFrame(
            dict(
                모형=["x"] * 3,
                학습=list(rv.ORIGINS),
                MASE=[0.1, np.nan, 0.2],
                판정=["충족"] * 3,
            )
        )
        self.assertFalse(rv.rank(cv).적격.any())

    def test_no_test_input(self):
        with self.assertRaises(ValueError):
            rv.compare("천식", self.cal)

    def test_invalid_length(self):
        with self.assertRaises(ValueError):
            rv.fit(rv.Model("test"), self.y[:80], self.cal[:103])

    def test_notebooks(self):
        files = list((ROOT / "notebooks/disease_review").glob("*.ipynb"))
        self.assertEqual({f.stem for f in files}, set(rv.OWNERS.values()))
        for f in files:
            cells = json.loads(f.read_text(encoding="utf8"))["cells"]
            code = [c for c in cells if c["cell_type"] == "code"]
            self.assertEqual(len(code), 10)
            for c in code:
                compile("".join(c["source"]), f.name, "exec")

    def test_withheld_keeps_baseline_and_reasons(self):
        tab = pd.DataFrame(
            {
                "평균": [1.2, np.nan, 2.0],
                "80개월 진단": ["JB", "충족", "비교용"],
                "104개월 진단": ["JB", "JB", np.nan],
            },
            index=["후보A", rv.REF, rv.BASE],
        )
        metrics = pd.DataFrame(
            dict(
                모형=[rv.BASE] * 3 + [rv.REF] * 3,
                기간=["전체", "1년차", "2년차"] * 2,
                MASE=[1.0, 0.8, 1.2, 0.9, 0.7, 1.1],
            )
        )
        row = rv.assess("눈병", tab, None, metrics, None)
        self.assertIn("보류", row["상태"])
        self.assertNotIn("후보", row)
        self.assertEqual(row["검증1순위_미적격"], "후보A")
        self.assertEqual((row["전년동월"], row["기준첫해"], row["고정모형_MASE"]), (1.0, 0.8, 0.9))
        self.assertIn("원점 실패", row["탈락사유"])
        self.assertNotIn(rv.BASE + ":", row["탈락사유"])

    def test_rolling_test_origins(self):
        y = pd.Series(
            1000 + 100 * np.sin(np.arange(128) * np.pi / 6) + np.arange(128),
            index=pd.date_range("2014-01", periods=128, freq="MS"),
        )
        cal = pd.DataFrame(
            dict(n_days=30, n_clinic_days=25, covid_days=0), index=y.index
        )[rv.CAL]
        table = rv.rolling_test("감기", y, cal, None)
        base = table[table.모형 == rv.BASE].set_index("학습")
        self.assertEqual(list(base.index), list(rv.TEST_ORIGINS))
        self.assertEqual(list(base.예측개월), [24, 18, 12, 6])
        first = rv.score(y[:104], y[104:], rv.seasonal_naive_forecast(y[:104], y.index[104:]))
        self.assertAlmostEqual(base.at[104, "MASE"], first["MASE"])
        with self.assertRaises(ValueError):
            rv.rolling_test("감기", y[:120], cal, None)
        with self.assertRaises(ValueError):
            rv.fit(rv.Model(rv.BASE, kind="naive"), y[:80], cal[:92], horizon=12)

    def test_optimizer_gap(self):
        from types import SimpleNamespace as NS

        def result(llf, alt_llf, converged=True):
            alt = NS(llf=alt_llf, mle_retvals={"converged": converged})
            return NS(llf=llf, model=NS(fit=lambda **kw: alt))

        self.assertAlmostEqual(rv.optimizer_gap(result(10.0, 10.01)), 0.01)
        for bad in [result(10.0, 10.2), result(10.0, 10.0, False), result(10.0, np.nan)]:
            with self.assertRaises(ValueError):
                rv.optimizer_gap(bad)

    def test_role_labels(self):
        for disease, role in rv.OWNERS.items():
            self.assertEqual(role, disease + "담당")
            result = rv.assess(disease, None, None, None, None)
            self.assertEqual(result["담당"], role)

    def test_unusable_actuals(self):
        actual = self.y[104:].copy()
        for bad in [np.nan, np.inf, -1]:
            actual.iloc[5] = bad
            with self.assertRaises(ValueError):
                rv.score(self.y[:104], actual, self.y[104:])

    def test_overlapping_months(self):
        for segment in [self.y[79:103], self.y[81:93], self.y[80:103]]:
            with self.assertRaises(ValueError):
                rv.score(self.y[:80], segment, segment)

    def test_reject_infinite_cv(self):
        cv = pd.DataFrame(
            dict(
                모형=["x"] * 3, 학습=rv.ORIGINS, MASE=[1, np.inf, 1], 판정=["충족"] * 3
            )
        )
        self.assertFalse(rv.rank(cv).적격.any())

    def test_reject_extra_target(self):
        with self.assertRaises(ValueError):
            rv.freeze("감기", self.y[:104], self.cal.assign(actual=self.y), None)

    def test_decision(self):
        info = {
            "입력 ADF p": 0.01,
            "입력 KPSS p": 0.05,
            "LB12 p": 0.05,
            "LB24 p": 0.1,
            "JB p": 0.5,
            "종합 통과": True,
        }
        self.assertEqual(rv.reason(info), "충족")
        info["종합 통과"] = False
        self.assertNotEqual(rv.reason(info), "충족")
        info["JB p"] = np.nan
        with self.assertRaises(ValueError):
            rv.reason(info)

    def test_no_winner_and_zero_error(self):
        pred = self.y.iloc[104:]
        fitted = {rv.BASE: (pred, None)}
        scores, paths = rv.evaluate("감기", self.y, fitted, None)
        self.assertEqual(len(paths), 24)
        self.assertEqual(scores.MASE.sum(), 0)
        self.assertIn("보류", rv.assess("감기", None, None, scores, None)["상태"])

    def test_optional_file(self):
        result, status = rv.optional_bridge("감기", None, None, None, None)
        self.assertIsNone(result)
        self.assertEqual(status, "미지정")
        result, status = rv.optional_bridge(
            "감기", None, None, None, ROOT / "tests" / "not_present.csv"
        )
        self.assertIsNone(result)
        self.assertIn("대조 실패", status)

    def test_bridge(self):
        origins = ["2018-08", "2019-08", "2020-08", "2022-08"]
        ref = pd.DataFrame(
            [
                dict(질환="감기", 기간="전체", 원점=o, 모형=m, MASE=1.0)
                for m in ["전년동월", "질환별 고정", "ARX", "VARX"]
                for o in origins
            ]
        )
        cv = ref[ref.원점 != "2022-08"].replace({"질환별 고정": rv.REF})
        scores = ref[ref.원점 == "2022-08"].replace({"질환별 고정": rv.REF})

        def check(frame):
            return rv.bridge("감기", cv, scores, rv.REF, frame)

        self.assertTrue(check(ref)["재현 확인"].eq("일치").all())
        ref.loc[0, "MASE"] = 1.2
        self.assertEqual(check(ref).iloc[0]["재현 확인"], "차이 확인 필요")
        for bad in [ref.iloc[1:], pd.concat([ref, ref]), ref.drop(columns="모형")]:
            with self.assertRaises(ValueError):
                check(bad)

    def test_real_fit_and_score(self):
        # 작은 합성 월별 시계열로 statsmodels 경로도 실행한다.
        y = pd.Series(
            np.expm1(5 + np.random.default_rng(12).normal(0, 0.3, 128)), index=self.idx
        )
        p, info, (_, interval) = rv.fit(
            rv.Model("synthetic", (1, 0, 0), design="none"), y[:104], self.cal
        )
        self.assertEqual(len(p), 24)
        self.assertTrue((interval.lower <= p).all() and (p <= interval.upper).all())
        self.assertTrue(np.isfinite(rv.score(y[:104], y[104:], p)["MASE"]))
        self.assertIn("종합 통과", info)


if __name__ == "__main__":
    unittest.main(verbosity=2)
