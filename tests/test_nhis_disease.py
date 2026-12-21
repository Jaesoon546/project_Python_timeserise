"""Checks for the four fixed-specification workflows. No server needed."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import nhis_ts as nt
import nhis_disease as nd


@pytest.mark.parametrize("D", [0, 1])
def test_design_is_origin_safe(fake_df, D):
    m = nt.to_monthly(nt.prepare(fake_df))
    spec = nt.Candidate("test", (0,1,2), (1-D,D,D,12), True)
    assert "covid" not in nd.design(m, spec, m.index[55])
    x = nd.design(m, spec, m.index[79])
    assert x.covid.iloc[80:].eq(1).all()
    assert ("Q2" in x) == (D == 0)
    assert not set(nt.PHASE_COLS).intersection(x)
    assert np.allclose(x.workdays, m.n_clinic_days-25)
    assert nd.design(m, spec, m.index[103]).covid.iloc[104:].eq(0).all()
    with pytest.raises(ValueError, match="2022-08"):
        nd.validation(m[nt.TARGET_COLS[0]], m, spec)


def test_forecast_dates_and_single_call():
    idx = pd.date_range("2022-09", periods=24, freq="MS")
    calls = []
    def predict(steps, exog):
        calls.append(steps)
        return SimpleNamespace(predicted_mean=np.ones(steps),
                               conf_int=lambda alpha: np.tile([0,2], (steps,1)))
    res = SimpleNamespace(model=SimpleNamespace(data=SimpleNamespace(
        row_labels=[pd.Timestamp("2022-08-01")])), get_forecast=predict)
    x = pd.DataFrame({"workdays": np.zeros(24)}, index=idx)
    with pytest.raises(ValueError, match="24개월"):
        nd.forecast(res,x.iloc[1:])
    pred = nd.forecast(res,x)
    assert calls == [24] and pred.index.equals(idx)
    assert np.allclose(pred.pred,np.expm1(1))
