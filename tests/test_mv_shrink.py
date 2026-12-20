import numpy as np
import pandas as pd
import pytest
import mv_shrink as sh


@pytest.mark.parametrize('family,param',[('Sparse',.03),('Bayesian',10.),('Regime',10.),('Restricted','pairs')])
def test_reconstruction_and_scale(family,param):
    rng = np.random.default_rng(7)
    y = rng.normal(size=(80,4))
    x = rng.normal(size=(80,3))
    phase = (np.arange(80)>60).astype(float)
    b,c,e,r = sh.fit(y,x,phase,(1,12),family,param)
    a = np.column_stack([y[11:-1],y[:-12]])
    if family=='Regime':
        a = np.column_stack([a,phase[12:,None]*y[11:-1]])
    np.testing.assert_allclose(a@b+np.column_stack([np.ones(68),x[12:]])@c+e,y[12:],atol=1e-9)
    scales = np.array([10,.1,2.,.8])
    _,_,err,rad = sh.fit(y*scales,x,phase,(1,12),family,param)
    np.testing.assert_allclose(e*scales,err,atol=1e-7)
    assert r==pytest.approx(rad,abs=1e-6)
    if family=='Restricted':
        assert not b[::2,1::2].any() and not b[1::2,::2].any()


def test_lasso_orthogonal_and_posterior_limit():
    a = np.eye(4)*2.
    np.testing.assert_allclose(sh.lasso(a,a,.2),np.eye(4)*.8)
    y = np.random.default_rng(12).normal(size=(104,4))
    x = np.empty((104,0))
    _,_,e,_ = sh.fit(y,x,np.zeros(104),(1,2),'Bayesian',1e-10)
    np.testing.assert_allclose(e,sh.ms.estimate(y,x,(1,2),0)[2],atol=1e-8)


def test_controlled_mc(fake_df):
    m = sh.ms.nt.to_monthly(sh.ms.nt.prepare(fake_df))
    z = m.copy()
    z.iloc[104:] = 0
    pd.testing.assert_frame_equal(sh.paired_mc(m,2),sh.paired_mc(z,2))


@pytest.mark.parametrize('family,param',[('Sparse',.01),('Bayesian',.1),('Regime',1.),('Restricted','first')])
def test_batched_refit(family,param):
    rng = np.random.default_rng(25)
    y = rng.normal(size=(3,79,4))
    x = rng.normal(size=(79,5))
    phase = (np.arange(79)>65).astype(float)
    lags = (1,2,3,12)
    result = sh.batch_errors(y,x,phase,lags,family,param)
    errors = [sh.fit(series,x,phase,lags,family,param)[2] for series in y]
    np.testing.assert_allclose(result,errors,atol=3e-6)
    stats = sh.port_stats(result)
    for lag in (12,24):
        r = len(lags)+int(family=='Regime')
        for i,e in enumerate(result):
            expected = sh.ms.diagnostics(e,r,0)['Port'+str(lag)]
            assert sh.ms.chi2.sf(stats[lag][i],16*(lag-r))==pytest.approx(expected)


def test_rolling_missing_and_complete():
    d = pd.DataFrame(dict(family=['Sparse']*6,model=['a']*3+['b']*3,
                          n=[56,68,80]*2,reference=[2.]*6,MASE=[1.,2.,3.,.5,np.nan,.4]))
    tab = sh.rolling(d)
    assert tab.iloc[0].mean_MASE==2 and np.isnan(tab.iloc[1].mean_MASE)
