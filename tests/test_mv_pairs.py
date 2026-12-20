from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
import pytest
import mv_pairs as mp
import mv_pair_mc as mc


@pytest.mark.parametrize("file", ["13_cold_eye", "14_cold_asthma"])
def test_pair_notebooks(file):
    path = Path(__file__).resolve().parents[1] / "notebooks" / (file + ".ipynb")
    notebook = nbformat.read(path, 4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            compile(cell.source, cell.id, "exec")


@pytest.mark.parametrize("j", [1, 2])
def test_pair_boundary(fake_df, j):
    nt = mp.ms.nt
    m = nt.to_monthly(nt.prepare(fake_df)).iloc[:104]
    a = mp.forecast(m, 80, j, mp.FOCUS[j][0], (1,))
    altered = m.copy()
    altered.loc[altered.index[80:], mp.ms.COLS + ["covid_days"]] = 0
    altered[mp.ms.COLS[3 - j]] = 0
    pd.testing.assert_frame_equal(a, mp.forecast(altered, 80, j, mp.FOCUS[j][0], (1,)))
    assert list(a.columns) == [mp.ms.COLS[0], mp.ms.COLS[j]]


@pytest.mark.parametrize("j", [1, 2])
def test_pair_estimators(j):
    rng = np.random.default_rng(123)
    y = rng.normal(size=(3, 103, 2))
    x = rng.normal(size=(103, 4))
    _, p, family, param = mp.FOCUS[j]
    lags = tuple(range(1, p + 1)) + (12,)
    batch = mc.batch(y, x, lags, family, param)
    for k, series in enumerate(y):
        err = mp.fit(series, x, None, lags, family, param)[2]
        np.testing.assert_allclose(err, batch[k], atol=1e-5)
    _, _, err, _ = mp.estimate(y[0], x, (1,), 0)
    d = mp.diagnostics(err, 1, 0, ["a", "b"])
    ref = mp.VAR(y[0], exog=x).fit(1)
    for h in (12, 24):
        assert d["Port" + str(h)] == pytest.approx(
            ref.test_whiteness(h, adjusted=True).pvalue
        )


def test_small_grid(monkeypatch, fake_df):
    m = mp.ms.nt.to_monthly(mp.ms.nt.prepare(fake_df)).iloc[:104]
    monkeypatch.setattr(mp.ms, "configs", lambda: [mp.FOCUS[1][0]])
    monkeypatch.setattr(mp.ms, "extra", lambda: [])
    monkeypatch.setattr(mp.ms, "LAGS", [(1, (1,))])
    monkeypatch.setattr(
        mp.ms.mv,
        "input_stationarity",
        lambda w, x: pd.DataFrame(
            {"정상": True, "ADF p": 0.01, "KPSS p": 0.1}, index=w.columns
        ),
    )
    _, d = mp.scan(m, 1, full=True)
    assert set(d.family) == {"Sparse", "Bayesian", "Regime", "VARX", "VARMAX"}
    assert set(d.n) == {80, 104}
    assert d.model.nunique() == 15
    d["passed"] = False
    assert all(frame.empty for frame in mp.validate(m, d))
