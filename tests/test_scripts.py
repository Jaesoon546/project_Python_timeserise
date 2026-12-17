"""스크립트와 노트북 전체 실행(스모크) 테스트."""
import os
import subprocess
import sys

import nbformat
import pandas as pd
import pytest

import run_notebook as rn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_inject_settings():
    nb = nbformat.read(rn.TEMPLATE, as_version=4)
    rn.inject_settings(nb, "천식", "/tmp/x.csv")
    first = next(c for c in nb.cells if c.cell_type == "code").source
    assert 'DISEASE = "천식"' in first and "LOCAL_CSV = '/tmp/x.csv'" in first


def test_template_has_no_outputs():
    """템플릿 원본에는 실행 결과(개인 분석 수치)가 저장되어 있으면 안 된다."""
    nb = nbformat.read(rn.TEMPLATE, as_version=4)
    assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code")


def test_make_synthetic_script(tmp_path):
    out = tmp_path / "s.csv"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_synthetic_data.py"), str(out)], check=True)
    assert pd.read_csv(out, encoding="utf-8-sig").shape == (3896, 24)


def test_run_notebook_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        rn.run("독감")
    with pytest.raises(FileNotFoundError):
        rn.run("감기", csv=str(tmp_path / "none.csv"))


@pytest.mark.slow
def test_template_runs_end_to_end(fake_csv, tmp_path):
    """합성 데이터로 템플릿 전체 실행 → 결과 파일이 모두 생기는지 확인 (약 1~2분)."""
    out = rn.run("눈병", csv=fake_csv, results=str(tmp_path))
    files = set(os.listdir(tmp_path / "eye"))
    expected = {"01_trend.png", "07_stationarity.csv", "09_valid_compare.csv", "09a_seasonal_terms.csv", "09b_rolling_origin_cv.csv",
                "10_test_metrics.csv", "10a_test_by_horizon.csv",
                "13_residual_tests.csv", "14_residual_diag.png", "summary.csv", os.path.basename(out)}
    assert expected <= files
    summary = pd.read_csv(tmp_path / "eye" / "summary.csv", encoding="utf-8-sig")
    assert summary.loc[0, "질환"] == "눈병" and summary.loc[0, "테스트 MASE"] > 0
