"""Regression coverage for the no-winner verification path, without NHIS data."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "notebooks/disease_review/run.py"
spec = importlib.util.spec_from_file_location("disease_cli", SCRIPT)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class VerifyWithheld(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.index = pd.date_range("2022-09", periods=24, freq="MS")
        baseline = np.tile(np.arange(1, 13), 2)
        self.paths = pd.DataFrame(
            {"실제": baseline + 2, cli.rv.BASE: baseline}, index=self.index
        )
        self.summary = pd.DataFrame([dict(
            질환="눈병", 담당=cli.rv.OWNERS["눈병"], 상태="적격 없음 · 채택 보류",
            전년동월=1, 기준첫해=1, 기준둘째해=1
        )])
        pd.DataFrame({"평균": [1.5], "최종적격": [False]}).to_csv(
            self.out / "07_selection.csv"
        )
        self.metrics = pd.DataFrame({
            "모형": cli.rv.BASE, "기간": ["전체", "1년차", "2년차"],
            "분모": 2, "MASE": 1,
        })

    def verify(self):
        self.paths.to_csv(self.out / "08_forecast.csv")
        self.metrics.to_csv(self.out / "08_metrics.csv")
        self.summary.to_csv(self.out / "10_summary.csv")
        return cli.verify(self.out, "눈병")

    def test_valid(self):
        self.assertEqual(self.verify().iloc[0]["전년동월"], 1)

    def test_repeated_dates(self):
        self.paths.index = [self.index[0]] * 24
        with self.assertRaisesRegex(ValueError, "예측 월"):
            self.verify()

    def test_wrong_repeat_even_with_equal_absolute_errors(self):
        self.paths.iloc[-1, 1] += 4
        with self.assertRaisesRegex(ValueError, "2년 반복"):
            self.verify()

    def test_nonfinite(self):
        self.paths["실제"] = np.inf
        with self.assertRaisesRegex(ValueError, "수치"):
            self.verify()

    def test_missing_baseline(self):
        del self.summary["전년동월"]
        with self.assertRaisesRegex(ValueError, "기준 성능"):
            self.verify()

    def test_invalid_scale(self):
        self.metrics["분모"] = np.inf
        with self.assertRaisesRegex(ValueError, "분모"):
            self.verify()
