"""스크립트와 질병담당 실행기 전체 실행(스모크) 테스트."""
import os
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNNER = os.path.join(ROOT, "notebooks", "disease_review", "run.py")


def test_make_synthetic_script(tmp_path):
    out = tmp_path / "s.csv"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_synthetic_data.py"), str(out)], check=True)
    assert pd.read_csv(out, encoding="utf-8-sig").shape == (3896, 24)


def test_runner_rejects_unknown_notebook():
    done = subprocess.run([sys.executable, RUNNER, "독감담당.ipynb"], capture_output=True)
    assert done.returncode != 0


@pytest.mark.slow
def test_disease_runner_end_to_end(fake_csv, tmp_path):
    """합성 데이터로 질병담당 10단계를 명령행에서 끝까지 실행하고 저장 결과를 검산한다."""
    env = dict(os.environ, NHIS_CSV=fake_csv, NHIS_RESULTS=str(tmp_path), MPLBACKEND="Agg")
    subprocess.run([sys.executable, RUNNER, "감기담당.ipynb"], check=True, env=env, capture_output=True)
    folder, = (tmp_path / "감기").iterdir()
    expected = {"01_environment.csv", "02_eda.png", "03_stl.png", "05_stationarity.csv", "07_selection.csv",
                "08_metrics.csv", "08_test_rolling.csv", "09_diagnostics.csv", "10_summary.csv"}
    assert expected <= {p.name for p in folder.iterdir()}
    subprocess.run([sys.executable, RUNNER, "--verify", str(folder)], check=True, env=env, capture_output=True)
