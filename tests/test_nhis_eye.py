import numpy as np
import pandas as pd
import pytest

import nhis_eye as ne
import nhis_ts as nt

C = nt.Candidate("eye", (2, 1, [1, 6]), (0, 1, 1, 12), True)


def test_observed_events_only(fake_df):
    m = nt.to_monthly(nt.prepare(fake_df))
    for effect in ne.EFFECTS:
        assert list(ne.design(m, C, m.index[67], effect)) == ["workdays"]
        x = ne.design(m, C, m.index[79], effect)
        altered = m.copy()
        altered.loc[m.index[80]:, "covid_days"] = 0
        pd.testing.assert_frame_equal(x, ne.design(altered, C, m.index[79], effect))
    assert ne.design(m, C, m.index[79], "초기 펄스").pulse.sum() == 1
    assert ne.design(m, C, m.index[79], "초기 감쇠").decay.iloc[77] == .5
    assert ne.design(m, C, m.index[79], "초기 램프").ramp.iloc[79] == 1
    assert "recovery" not in ne.design(m, C, m.index[79], "해제 시나리오")
    x = ne.design(m, C, m.index[103], "해제 시나리오")
    assert x.recovery.iloc[103] == pytest.approx(4/6)
    assert x.recovery.iloc[105] == 1


def test_no_test_data_or_auxiliary_selection(fake_df):
    m = nt.to_monthly(nt.prepare(fake_df))
    with pytest.raises(ValueError, match="2022-08"):
        ne.compare(m[nt.TARGET_COLS[1]], m, C)
    table = pd.DataFrame({"적격": [True, True, False, True], "검증 MASE": [.8,.8,.5,.1],
                          "롤링 평균": [1.7,1.6,1.5,1.]},
                         index=["기본","초기 감쇠","초기 펄스",ne.UCM[0]])
    assert ne.choose(table) == "초기 감쇠"
    with pytest.raises(RuntimeError):
        ne.choose(table.assign(적격=False))


def test_incomplete_windows_and_failed_refit(fake_df, monkeypatch):
    m = nt.to_monthly(nt.prepare(fake_df)).iloc[:104]
    def fake_origin(y, monthly, candidate, n):
        return [{"모형": name, "분류": "개입", "원점": y.index[n-1].strftime("%Y-%m"),
                 "오류": "", "MASE": .8 if n != 104 and not (name == "초기 램프" and n == 56) else np.nan,
                 "종합 통과": not (name == "초기 펄스" and n == 104)} for name in ne.EFFECTS]
    monkeypatch.setattr(ne, "_origin", fake_origin)
    s, _ = ne.compare(m[nt.TARGET_COLS[1]], m, C)
    assert np.isnan(s.loc["초기 램프", "롤링 평균"])
    assert not s.loc["초기 램프", "적격"] and not s.loc["초기 펄스", "적격"]
    assert s.loc["기본", "적격"]
