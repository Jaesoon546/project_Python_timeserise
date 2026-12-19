import pandas as pd
import pytest

import nhis_ts as nt
import nhis_disease as nd
import nhis_selection as ns


def test_selection_boundary(fake_df):
    m = nt.to_monthly(nt.prepare(fake_df))
    y = m[nt.disease_info("눈병")["col"]]
    with pytest.raises(ValueError, match="2022-08"):
        ns.screen("눈병", y, m)
    with pytest.raises(ValueError, match="예측 대상"):
        ns.screen("피부염", y.iloc[:104], m.iloc[:104])
    c, k = list(ns.candidates("피부염"))[-1]
    x = nd.design(m, c, m.index[79], k)
    assert k == 3 and "sin3" in x and "Q2" not in x
    assert x.covid.iloc[80:].eq(1).all()


def test_rejection_and_tiebreak():
    names = [c.name for c, k in ns.candidates("눈병")]
    df = pd.DataFrame({"적격": [False, True, True], "검증 MASE": [.2, .5, .5],
                       "롤링 평균": [.3, .9, .8]}, index=names[:3])
    assert ns.choose("눈병", df)[0].name == names[2]
    with pytest.raises(RuntimeError, match="테스트 보류"):
        ns.choose("눈병", df.assign(적격=False))


def test_refit_failure_excluded(fake_df, monkeypatch):
    m = nt.to_monthly(nt.prepare(fake_df)).iloc[:104]
    y = m[nt.disease_info("눈병")["col"]]
    cv = pd.DataFrame({"원점": [56, 68, 80], "MASE": [1, 1, .7], "적합 경고": [""]*3})
    monkeypatch.setattr(nd, "validation", lambda *args: (cv, {"종합 통과": True}, None))
    monkeypatch.setattr(nd, "fit", lambda *args: (None, ""))
    monkeypatch.setattr(nd, "diagnostics", lambda *args: {"종합 통과": False})
    table = ns.screen("눈병", y, m)
    assert len(table) == 40 and not table["적격"].any()
    assert table["제외 사유"].eq("104개월 진단").all()


def test_eye_sparse_orders_only():
    eye = [c for c, _ in ns.candidates("눈병")]
    skin = [c for c, _ in ns.candidates("피부염")]
    assert len({c.name for c in eye}) == len(eye) == 40
    assert len(skin) == 32 and all(isinstance(c.order[0], int) for c in skin)
    assert all(c.seasonal_order == (0, 1, 1, 12) for c in eye)
    assert any(c.order == ([1, 2, 6], 1, 0) for c in eye)
    assert any(c.order == (2, 1, 1) for c in eye)
