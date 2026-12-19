import numpy as np
import pandas as pd
import pytest

import mv_pipeline as pipe
import nhis_ts as nt
import var_review as vr


@pytest.fixture
def data(fake_df):
    return nt.to_monthly(nt.prepare(fake_df))


@pytest.mark.parametrize("kind", ["mixed", "d1", "D12", "level"])
def test_roundtrip(data, kind):
    z = np.log1p(data[nt.TARGET_COLS])
    path = pipe.transform(z, kind).iloc[-24:].to_numpy()
    np.testing.assert_allclose(pipe.restore(path, z.iloc[:-24], kind), z.iloc[-24:])


def test_future_values_and_end_date_ignored(data):
    spec = pipe.Spec("VARX", "d1", k=4, decay=True)
    train = data[nt.TARGET_COLS].iloc[:80]
    before = pipe.forecast(train, data.iloc[:104], spec)
    changed = data.iloc[:104].copy()
    changed.loc[changed.index[80:], nt.TARGET_COLS + ["covid_days"]] = 0
    after = pipe.forecast(train, changed, spec)
    pd.testing.assert_frame_equal(before["pred"], after["pred"])
    for key in ("lower","upper"):
        assert np.isfinite(before[key]).all().all()
    x = pipe.design(data, data.index[55], spec, "hold")
    assert "covid" not in x and "decay" not in x
    assert "decay" not in pipe.design(data, data.index[79], spec, "omit")
    with pytest.raises(ValueError, match="104|2022-08"):
        pipe.evaluate(data, {})
    with pytest.raises(ValueError, match="사후"):
        pipe.evaluate(data.iloc[:104], {}, policy="actual")


def test_no_candidates_and_failed_refit(data, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("고의 실패")
    monkeypatch.setattr(pipe, "forecast", fail)
    table, audit, cv, _, fits, _ = pipe.evaluate(data.iloc[:104], {"bad": pipe.Spec("VARX")})
    assert pipe.select(table) == {} and not fits
    assert audit.오류.ne("").all() and len(cv) == 12
    assert not pipe.allowed(pipe.Spec("VAR"), {"수렴": True, "정상성 통과": np.nan})


def test_var_interval_propagation():
    class Noise:
        sigma_u = np.eye(4)
        def ma_rep(self, n):
            return np.array([np.eye(4)] + [np.zeros((4,4))]*n)
    s = pipe.var_se(Noise(), "mixed", 24)
    np.testing.assert_allclose(s[12]**2, [16,16,16,2])
    np.testing.assert_allclose(pipe.var_se(Noise(), "d1", 24)[-1]**2, 24)


def test_rank_failure_not_evidence(data, monkeypatch):
    def fail(*args):
        raise np.linalg.LinAlgError()
    monkeypatch.setattr(vr,"select_coint_rank",fail)
    z = np.log1p(data[nt.TARGET_COLS].iloc[:80])
    r = vr.cointegration(z,vr.stationarity(z))
    assert r.numerical_warning.all() and not r.vecm_allowed.any()
