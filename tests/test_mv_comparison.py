from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

import mv_comparison as mc


@pytest.fixture(scope="module")
def monthly(fake_df):
    return mc.nt.to_monthly(mc.nt.prepare(fake_df))


def test_notebook():
    nb = nbformat.read(Path(__file__).resolve().parents[1] / "notebooks/12_multivariate_comparison.ipynb", 4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert not cell.outputs
            compile(cell.source, cell.id, "exec")


def test_fixed_design_and_information_boundary(monthly):
    train = monthly[mc.COLS].iloc[:80]
    calendar = monthly[mc.CALENDAR].iloc[:104].copy()
    z,w,x,f = mc.prepare(train,calendar)
    assert len(x.columns) == 10 and f.covid.eq(0).all()
    altered = calendar.copy()
    altered.loc[f.index,"covid_days"] = 0
    pd.testing.assert_frame_equal(mc.prepare(train,altered)[3],f)
    with pytest.raises(ValueError):
        mc.prepare(train,monthly.iloc[:104])
    with pytest.raises(ValueError):
        mc.prepare(train,calendar.iloc[:-1])
    expected = mc.pipe.forecast(train, calendar, mc.X_SPEC)["pred"]
    pred, _, _ = mc.origin(train,calendar,False,False)
    for col in mc.COLS:
        np.testing.assert_allclose(pred["VARX",col],expected[col])
    changed = train.copy()
    changed[mc.COLS[-1]] *= np.linspace(1,1.5,len(train))
    pred2, _, _ = mc.origin(changed,calendar,False,False)
    for col in mc.COLS[:-1]:
        np.testing.assert_allclose(pred["ARX",col],pred2["ARX",col])
    assert not np.allclose(pred["VARX",mc.COLS[0]],pred2["VARX",mc.COLS[0]])


def test_missing_origin_and_paired_difference(monthly,monkeypatch):
    def fail(*args):
        raise ValueError("미수렴")
    monkeypatch.setattr(mc,"state_fit",fail)
    out = mc.run(monthly,include_reference=False,progress=lambda _:None)
    assert out["paths"].groupby(["원점","모형","질환"]).size().eq(24).all()
    assert len(out["diagnostics"].query("상태 == '제외'")) >= 32
    assert out["comparisons"].query("비교 == 'VARMAX(1,0) → VARMAX(1,1)'")["테스트 MASE 감소"].isna().all()
    s = out["summary"].pivot(index="질환",columns="모형",values="테스트")
    gain = out["comparisons"].query("비교 == 'ARX → VARX'").set_index("질환")
    np.testing.assert_allclose(gain.loc[s.index,"테스트 MASE 감소"],s.ARX-s.VARX)
    missed = out["scores"].query("원점 != '2019-08' or 모형 != 'ARX'")
    assert mc.averages(missed).query("모형 == 'ARX'").롤링평균.isna().all()
    assert "제외 질환" in mc.report(out)


def test_matrix_orientation_and_ma_scoring(monthly, monkeypatch):
    observed = []
    def exact(w, x, future, q):
        observed.append((len(w),len(future),q))
        path = pd.DataFrame(0.,index=future.index,columns=w.columns)
        return path,w.iloc[1:],{"AR반경":.5,"MA반경":.4 if q else np.nan}
    monkeypatch.setattr(mc,"state_fit",exact)
    results = mc.run(monthly, include_reference=False, progress=lambda _: None)
    assert observed == [(n-1,24,q) for n in mc.ORIGINS for q in (0,1)]
    comp = results['comparisons'].query("비교 == 'VARMAX(1,0) → VARMAX(1,1)'")
    assert comp["테스트 MASE 감소"].eq(0).all()
    mat = results["coefficients"].query("원점 == '2020-08' and 모형 == 'VARX'")
    z,w,x,f = mc.prepare(monthly[mc.COLS].iloc[:80],monthly[mc.CALENDAR].iloc[:104])
    r = mc.VAR(w, exog=x).fit(1)
    np.testing.assert_allclose(mat.pivot(index="대상",columns="시차변수",values="계수").loc[mc.NAMES,mc.NAMES],
                               r.coefs[0])
