import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
import numpy as np
import pandas as pd
import pytest

from rolling_audit import nested
from audit_evidence import check_paths


def sample():
    return pd.DataFrame({"a": np.arange(104.)+1}, index=pd.date_range("2014-01", periods=104, freq="MS"))


def last(train, dates):
    return pd.DataFrame({"a": train.a.iloc[-1]}, index=dates)


def test_nested_boundary():
    y = sample()
    changed = y.copy()
    changed.iloc[68:] *= 5
    models = {"last": last, "offset": lambda t, d: last(t, d)+12}
    traces, scores = [nested(frame, models, last, (68,)) for frame in (y, changed)]
    pd.testing.assert_frame_equal(traces[0], scores[0])
    assert set(traces[0].inner) == {32, 38, 44}
    assert traces[1].model.item() == scores[1].model.item() == "offset"
    assert scores[1].mase.item() > traces[1].mase.item()


def test_missing_fold_disqualifies_not_averaged():
    def bad(t, d):
        return last(t, d) + (np.nan if len(t) == 38 else 12)
    trace, rank = nested(sample(), {"bad": bad, "ok": last}, last, (68,))
    assert trace.loss.isna().sum() == 1
    assert rank.model.item() == "ok"
    with pytest.raises(ValueError, match="no eligible"):
        nested(sample(), {"bad": bad}, last, (68,))


def test_outer_failure_no_reselection():
    def bad(t, d):
        return last(t, d) + (np.nan if len(t) == 68 else 12)
    with pytest.raises(ValueError, match="nonfinite"):
        nested(sample(), {"bad": bad, "ok": last}, last, (68,))


@pytest.mark.parametrize("change", ["dates", "actual", "score", "duplicate", "none"])
def test_team_evidence(change):
    y = sample().a
    dates = y.index[56:80]
    p = pd.DataFrame({"모형":"m", "질환":"감기", "원점":"2018-08", "월": dates,
                      "실제": y.loc[dates].values, "예측": y.loc[dates].values+12})
    s = pd.DataFrame([dict(모형="m", 질환="감기", 원점="2018-08", 기간="전체", MASE=1.)])
    if change == "none":
        assert check_paths(p, s, y, "m", "감기", (56,)) == [1.]
        return
    if change == "dates":
        p.loc[0, "월"] = dates[1]
    if change == "actual":
        p.loc[0, "실제"] += 1
    if change == "score":
        s.loc[0, "MASE"] = 0
    if change == "duplicate":
        p = pd.concat([p, p])
    with pytest.raises(ValueError):
        check_paths(p, s, y, "m", "감기", (56,))


def test_ipython_worker(tmp_path):
    book = tmp_path/"test.ipynb"
    worker = Path(__file__).resolve().parents[1]/"scripts"/"run_cells.py"
    for fail in [False, True]:
        nb = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_code_cell("a = 7"),
            nbformat.v4.new_code_cell("raise ValueError('failed')" if fail else "assert a == 7"),
        ])
        nbformat.write(nb, book)
        before = book.read_bytes()
        result = subprocess.run([sys.executable, str(worker), str(book)], timeout=60,
                                env=dict(os.environ, IPYTHONDIR=str(tmp_path/"ipython")))
        assert (result.returncode != 0) == fail
        assert book.read_bytes() == before


def test_team_pipeline(tmp_path, fake_csv):
    import shutil

    project = tmp_path/"project"
    root = Path(__file__).resolve().parents[1]
    for sub in ("scripts", "src"):
        (project/sub).mkdir(parents=True)
        for path in (root/sub).glob("*.py"):
            shutil.copy(path, project/sub)
    (project/"notebooks").mkdir()
    source = """
import pandas as pd, os
from pathlib import Path
LOCAL_CSV = None
out = Path(os.environ["NHIS_RESULTS"])
daily = pd.read_csv(LOCAL_CSV, parse_dates=["날짜"]).set_index("날짜")
y = daily["감기진료건수"].resample("MS").sum()
paths, scores = [], []
for n in (56,68,80,104):
    key = dict(모형="fixture", 질환="감기", 원점=y.index[n-1].strftime("%Y-%m"))
    series = y.iloc[n:n+24]
    pred = y.iloc[n-1]
    paths.append(pd.DataFrame(dict(**key, 월=series.index, 실제=series.values, 예측=pred)))
    scores.append(dict(**key, 기간="전체", MASE=(series-pred).abs().mean()/y.iloc[:n].diff(12).abs().mean()))
pd.concat(paths).to_csv(out/"paths.csv", index=False)
pd.DataFrame(scores).to_csv(out/"scores.csv", index=False)
"""
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    nbformat.write(nb, project/"notebooks"/"fixture.ipynb")
    jobs = tmp_path/"jobs.json"
    jobs.write_text(json.dumps([dict(notebook="fixture.ipynb", model="fixture", target="감기")]))
    subprocess.run([sys.executable, str(project/"scripts"/"audit_project.py"), "--csv",
                    str(fake_csv), "--profile", "team", "--team", str(jobs)], check=True, timeout=120)
    record, = project.glob("results/audit/*/manifest.json")
    assert json.loads(record.read_text(encoding="utf-8"))["status"] == "passed"


def test_export_team(tmp_path):
    from audit_evidence import export_team
    series = pd.Series(np.arange(128.), index=pd.date_range("2014-01", periods=128, freq="MS"))
    predictions = {n: series.iloc[n:n+24] - 12 for n in [56, 68, 80, 104]}
    export_team(series, predictions, "base", "감기", tmp_path)
    assert len(pd.read_csv(tmp_path/"paths.csv")) == 96
    assert (pd.read_csv(tmp_path/"scores.csv").MASE == 1).all()
    with pytest.raises(FileExistsError):
        export_team(series, predictions, "base", "감기", tmp_path)
    predictions.pop(104)
    with pytest.raises(ValueError, match="four"):
        export_team(series, predictions, "base", "감기", tmp_path)


def test_hidden_future(monkeypatch, fake_df):
    import pair_audit as pa
    nt = pa.mp.ms.nt
    m = nt.to_monthly(nt.prepare(fake_df))
    def one(y, grid, baseline):
        assert len(grid) == 24
        train, dates = y.iloc[:80], y.index[80:104]
        return [fn(train, dates) for fn in (grid["Bayesian_K4_p4_L12_10.0"], baseline)]
    monkeypatch.setattr(pa, "nested", one)
    before = pa.pair_study(m, 1)
    m.loc[m.index[80:], pa.mp.ms.COLS + ["covid_days"]] = 0
    for old, new in zip(before, pa.pair_study(m, 1)):
        pd.testing.assert_frame_equal(old, new)
