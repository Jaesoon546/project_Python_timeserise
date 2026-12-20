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
        self.assertEqual({f.stem for f in files},set(rv.OWNERS.values()))
        for f in files:
            cells = json.loads(f.read_text(encoding="utf8"))["cells"]
            code = [c for c in cells if c["cell_type"] == "code"]
            self.assertEqual(len(code), 10)
            for c in code:
                compile("".join(c["source"]), f.name, "exec")

    def test_role_labels(self):
        for disease, role in rv.OWNERS.items():
            self.assertEqual(role, disease + "담당")
            result = rv.assess(disease, None, None, None, None)
            self.assertEqual(result["담당"], role)


if __name__ == "__main__":
    unittest.main(verbosity=2)
