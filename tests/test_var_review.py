"""No personal data or server required."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.api import VAR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import var_review as vr


def sample():
    rng = np.random.default_rng(42)
    d = pd.DataFrame(
        rng.integers(10000, 16000, (128, 4)),
        index=pd.date_range("2014-01", periods=128, freq="MS"),
        columns=vr.nt.TARGET_COLS,
    )
    d["n_days"] = d.index.days_in_month
    d["n_workdays"] = rng.integers(18, 24, len(d))
    d["n_clinic_days"] = d["n_workdays"] + 4
    d["covid_days"] = 0
    d.iloc[74:100, -1] = 28
    return d


def test_no_test_use():
    d = sample()
    before = vr.run(d)
    d.iloc[104:, :] = -999
    after = vr.run(d)
    for key in before:
        pd.testing.assert_frame_equal(before[key], after[key])
    assert before["paired"].p_exploratory.min() >= 0.5
    assert before["loss_gap"].horizon.max() == 24


def test_policy():
    d = sample()
    assert vr.design(d, 80, 2, "hold")[80:, -1].sum() == 24
    assert vr.design(d, 80, 2, "actual")[80:, -1].sum() == 20
    assert vr.design(d, 56, 2, "hold").shape[1] == 5


def test_fevd():
    x = sample().iloc[:80, :4].to_numpy(float)
    r = VAR(x).fit(2)
    raw, _, g = vr.sensitivity(r, list("abcd"))
    assert len(raw) == 384 and len(g) == 208
    np.testing.assert_allclose(raw.groupby(["ordering", "target"]).pct.sum(), 100)
    for perm in [(0, 1, 2, 3), (3, 2, 1, 0), (2, 0, 3, 1)]:
        ix = np.argsort(perm)
        ref = VAR(x[:, perm]).fit(2).fevd(12).decomp[ix, -1][:, ix]
        key = "".join(map(str, perm))
        np.testing.assert_allclose(
            raw[raw.ordering == key].pct.to_numpy().reshape(4, 4), 100 * ref, atol=1e-8
        )


def test_bad_month():
    d = sample()
    with pytest.raises(ValueError, match="날짜"):
        vr.run(d.drop(d.index[3]))
    d.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="음수"):
        vr.run(d)


def test_origin_policy_cannot_see_future():
    import nhis_mv as mv

    x = vr.nt.make_exog_monthly(sample())
    for n in (56, 68, 80, 104):
        origin = x.index[n-1]
        changed = x.copy()
        changed.iloc[n:, -1] = 1 - changed.iloc[n:, -1]
        held = mv.policy_exog(x, origin)
        pd.testing.assert_frame_equal(held, mv.policy_exog(changed, origin))
        pd.testing.assert_frame_equal(held.iloc[:n], x.iloc[:n])
        assert held.iloc[n:].covid.eq(x.loc[origin, "covid"]).all()
    assert "covid" not in mv.policy_exog(x, origin, "omit")
    pd.testing.assert_frame_equal(mv.policy_exog(x, origin, "actual"), x)
    with pytest.raises(ValueError):
        mv.policy_exog(x, origin, "unknown")
