import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.api import VAR

import mv_search as ms


def test_statistics_match_reference():
    y = np.random.default_rng(83).normal(size=(104,4))
    r = VAR(y).fit(2)
    _,_,e,radius = ms.estimate(y,np.empty((104,0)),(1,2),0)
    np.testing.assert_allclose(e,r.resid)
    assert radius == pytest.approx(1/min(abs(r.roots)))
    t = ms.diagnostics(e,2,0)
    for h in (12,24):
        assert t['Port'+str(h)] == pytest.approx(r.test_whiteness(h,adjusted=True).pvalue)
    assert t['JointJB'] == pytest.approx(r.test_normality().pvalue)
    lb = ms.mv.residual_lb(pd.DataFrame(e,columns=ms.COLS),(12,24))
    np.testing.assert_allclose(lb.values,[[t[c+'LB12'],t[c+'LB24']] for c in ms.NAMES])


def test_intersection():
    a = pd.DataFrame(dict(family=['VARX']*4,model=['a','a','b','b'],
                          n=[80,104]*2,passed=[True,False,False,True]))
    counts, passed = ms.summary(a)
    assert not passed and counts.loc['VARX','both']==0
    assert ms.evaluate(None,a)['scores'].empty
    with pytest.raises(ValueError):
        ms.summary(a.iloc[1:])


def test_policy_and_forecast(fake_df):
    m = ms.nt.to_monthly(ms.nt.prepare(fake_df))
    train = m[ms.COLS].iloc[:80]
    cal = m[ms.CAL].iloc[:104].copy()
    alt = cal.copy()
    alt.iloc[80:,alt.columns.get_loc('covid_days')] = 0
    for event in ('step+decay','fraction+ramp:cal','step+pulse'):
        pd.testing.assert_frame_equal(ms.design(cal,train.index[-1],'d1',4,event),
                                      ms.design(alt,train.index[-1],'d1',4,event))
    row = pd.Series(dict(kind='d1',k=4,event='step',p=1,s12=False,ma_type=0))
    pred = ms.predict(train,cal,row)
    expected = ms.pipe.forecast(train,cal,ms.pipe.Spec('VARX','d1',p=1,k=4))['pred']
    np.testing.assert_allclose(pred,expected)
    pd.testing.assert_frame_equal(ms.baseline_mc(m,3),ms.baseline_mc(m,3))


@pytest.mark.parametrize('structure',[1,2])
def test_ma_recursion(structure):
    rng = np.random.default_rng(52)
    e = rng.normal(size=(401,4))
    y = e[1:]+.4*e[:-1]
    beta,theta,err,_ = ms.estimate(y,np.empty((400,0)),(1,),structure)
    assert np.all(np.abs(theta)<1)
    fitted = np.column_stack([np.ones(399),y[:-1]])@beta
    np.testing.assert_allclose(y[1:],fitted+err+np.vstack([np.zeros(4),err[:-1]])*theta,atol=1e-9)
