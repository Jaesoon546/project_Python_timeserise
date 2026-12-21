"""합성 시계열과 임시 실행 폴더로 검증한다. DB 접속과 원본 파일이 필요 없다."""

import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import disease_stages as ds
import eye_backtest as eye


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.y = pd.Series(
            100 + np.arange(104), index=pd.date_range("2014-01", periods=104, freq="MS")
        )

    def test_endpoints(self):
        outer, inner, paths = eye.backtest(self.y)
        self.assertEqual(len(outer), 9)
        self.assertEqual(len(paths), 72)
        for (_, part), end, count in zip(
            inner.groupby("외부원점"), [56, 68, 80], [1, 3, 5]
        ):
            self.assertEqual(len(part), count)
            self.assertEqual(part.평가끝.max(), end)
            self.assertTrue((part.평가끝 - part.내부학습 == 24).all())

    def test_no_future_leak(self):
        original = eye.backtest(self.y)
        changed = self.y.copy()
        changed.iloc[56:] *= 3
        new = eye.backtest(changed)
        pd.testing.assert_frame_equal(
            original[2].iloc[:24].drop(columns="실제"),
            new[2].iloc[:24].drop(columns="실제"),
        )
        self.assertNotEqual(original[0].선택MASE.iloc[0], new[0].선택MASE.iloc[0])

    def test_reject_test_and_invalid_history(self):
        for s in [
            self.y.iloc[:-1],
            self.y.reindex(
                pd.date_range("2014-01", periods=128, freq="MS"), fill_value=100
            ),
            self.y * 0,
        ]:
            with self.assertRaises(ValueError):
                eye.backtest(s)

    def test_month_alignment(self):
        training = self.y.iloc[:56]
        pred = eye.forecasts(training)
        self.assertEqual(pred.index[0], self.y.index[56])
        expected = training.iloc[[-36, -24, -12]].median()
        self.assertEqual(pred[eye.PROFILE].iloc[0], expected)
        np.testing.assert_allclose(pred.iloc[:12], pred.iloc[12:])


class SharedTests(unittest.TestCase):
    def test_shared_pipeline_and_output(self):
        idx = pd.date_range("2014-01", periods=128, freq="MS")
        df = pd.DataFrame({"감기진료건수": np.arange(128) + 10}, index=idx)
        with TemporaryDirectory() as tmp, patch.object(ds.rv, "load", return_value=df):
            out = Path(tmp) / "check"
            a = ds.Analysis("감기", show=False, folder=out)
            self.assertEqual(len(a.train), 80)
            self.assertEqual(a.split().학습.tolist(), [56, 68, 80, 104])
            self.assertTrue((out / "01_environment.csv").is_file())
            self.assertFalse(list(out.glob("*.tmp")))
            with self.assertRaises(FileExistsError):
                ds.Analysis("감기", show=False, folder=out)

    def test_verify_changed_forecast(self):
        spec = importlib.util.spec_from_file_location(
            "review_cli", ROOT / "notebooks" / "disease_review" / "run.py"
        )
        cli = importlib.util.module_from_spec(spec)
        with patch.dict("os.environ", {}), patch.object(sys, "path", list(sys.path)):
            spec.loader.exec_module(cli)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def put(stem, df):
                df.to_csv(folder / (stem + ".csv"))

            put(
                "10_summary",
                pd.DataFrame(
                    [
                        dict(
                            담당="감기담당",
                            질환="감기",
                            후보="X",
                            테스트=1,
                            첫해=1,
                            둘째해=1,
                            전년동월=2,
                            기준첫해=2,
                            기준둘째해=2,
                        )
                    ]
                ),
            )
            put(
                "07_selection",
                pd.DataFrame({"최종적격": [True], "평균": [1]}, index=["X"]),
            )
            put("09_diagnostics", pd.DataFrame({"판정": ["충족"]}, index=["X"]))
            put(
                "08_metrics",
                pd.DataFrame(
                    [
                        dict(모형=m, 기간=t, MASE=v, 분모=1)
                        for m, v in [("X", 1), ("전년동월", 2)]
                        for t in ["전체", "1년차", "2년차"]
                    ]
                ),
            )
            paths = pd.DataFrame(
                dict(실제=5, X=4, 전년동월=3, 하한=2, 상한=6),
                index=pd.date_range("2022-09", periods=24, freq="MS"),
            )
            put("08_forecast", paths)
            self.assertEqual(len(cli.verify(folder, "감기")), 1)
            paths.iloc[0, 1] = 5
            put("08_forecast", paths)
            with self.assertRaisesRegex(ValueError, "MASE"):
                cli.verify(folder, "감기")


if __name__ == "__main__":
    unittest.main(verbosity=2)
