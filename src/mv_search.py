"""Conditional VAR models with optional exogenous inputs and diagonal MA(1)."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import chi2, jarque_bera
import nhis_ts as nt
import nhis_mv as mv
import mv_pipeline as pipe
from mv_comparison import COLS, CALENDAR, NAMES

CAL = CALENDAR + ["n_workdays","n_holiday_weekday"]
LAGS = [(p, tuple(range(1,p+1))+extra) for p in range(1,7) for extra in ((),(12,))]
EVENTS = ('none','step','pulse','ramp','decay','step+pulse','step+ramp','step+decay')
LIMIT = 1/1.000001


def design(cal, end, kind, k, event):
    if k < 0:
        return pd.DataFrame(index=cal.index)
    x = nt.make_exog_monthly(cal, use_quarter=False, fourier_k=k)
    policy = nt.policy_exog(x, end, 'hold')
    step = policy.pop('covid')
    if event.endswith(':cal'):
        policy["sat"] = cal.n_clinic_days - cal.n_workdays
        policy["holiday"] = cal.n_holiday_weekday
        policy["days"] = cal.n_days
        event = event[:-4]
    if 'fraction' in event:
        frac = cal.covid_days / cal.n_days
        policy["fraction"] = frac.where(cal.index<=end,frac.loc[end])
    start = step.loc[:end].diff().eq(1)
    if start.any():
        t = np.arange(len(cal)) - cal.index.get_loc(start.idxmax())
        values = dict(step=step, pulse=(t==0).astype(float),
                      ramp=np.clip(t,0,12)/12, decay=np.where(t>=0,np.exp2(-t/3),0))
        for name in event.split('+'):
            if name in values:
                policy[name] = values[name]
    if kind in ('D12','mixed'):
        # mixed uses a common seasonal difference of X for all four equations.
        policy = policy.diff(12)
    if kind == 'd1':
        policy = policy.diff()
    return policy.loc[:,policy.loc[:end].nunique()>1]


def estimate(y, x, lags, q):
    """q codes the MA structure (0 absent, 1 diagonal, 2 shared), never an MA order."""
    n = len(y)
    h = max(lags)
    a = np.column_stack([np.ones(n-h), x[h:]]+[y[h-j:n-j] for j in lags])
    b = y[h:]
    if len(a)-a.shape[1]-int(q>0) < 8 or np.linalg.matrix_rank(a) != a.shape[1]:
        raise ValueError('rank/df')
    beta = np.linalg.lstsq(a,b,rcond=None)[0]
    theta = np.zeros(4)
    e = b-a@beta
    if q == 2:
        # Scalar MA shared by the four equations. Profile the innovation covariance.
        def solve_all(v):
            left = lfilter([1.],[1.,v],a,axis=0)
            right = lfilter([1.],[1.,v],b,axis=0)
            coef = np.linalg.lstsq(left,right,rcond=None)[0]
            return coef,right-left@coef
        def obj(v):
            err = solve_all(v)[1]
            return np.linalg.slogdet(err.T@err)[1]
        opt = minimize_scalar(obj,bounds=(-.99999,.99999),method='bounded',options={'xatol':1e-6})
        if not opt.success or not np.isfinite(opt.fun) or abs(opt.x)>.99998:
            raise ValueError('MA boundary/convergence')
        theta[:] = opt.x
        beta,e = solve_all(opt.x)
    elif q:
        for i in range(4):
            data = np.column_stack([a,b[:,i]])
            def solve(v):
                z = lfilter([1.],[1.,v],data,axis=0)
                c = np.linalg.lstsq(z[:,:-1],z[:,-1],rcond=None)[0]
                return c,z[:,-1]-z[:,:-1]@c
            fit = minimize_scalar(lambda v: np.sum(solve(v)[1]**2),bounds=(-.99999,.99999),
                                  method='bounded',options={'xatol':1e-6})
            if not fit.success or not np.isfinite(fit.fun) or abs(fit.x)>.99998:
                raise ValueError('MA boundary/convergence')
            theta[i] = fit.x
            beta[:,i], e[:,i] = solve(fit.x)
    comp = np.eye(4*h,k=-4)
    for j, block in zip(lags,np.split(beta[1+x.shape[1]:],len(lags))):
        comp[:4,4*(j-1):4*j] = block.T
    return beta,theta,e,float(max(abs(np.linalg.eigvals(comp))))


def diagnostics(e, r, q):
    n = len(e)
    u = e-e.mean(axis=0)
    cov = u.T@u/n
    z = np.linalg.solve(np.linalg.cholesky(cov),u.T).T
    joint = chi2.sf(n*((z**3).mean(0)**2/6+((z**4).mean(0)-3)**2/24).sum(),8)
    ss = (u*u).sum(0)
    lb, port = np.zeros(4),0.
    out = dict(JointJB=joint)
    for h in range(1,25):
        lb += ((u[h:]*u[:-h]).sum(0)/ss)**2/(n-h)
        port += np.sum((z[h:].T@z[:-h])**2)/(n-h)
        if h in (12,24):
            out['Port'+str(h)] = chi2.sf(port,16*(h-r)-(0,4,1)[q])
            for col,pv in zip(NAMES,chi2.sf(n*(n+2)*lb,h)):
                out[col+'LB'+str(h)] = pv
    out.update({col+'JB':v for col,v in zip(NAMES,jarque_bera(u,axis=0).pvalue)})
    return out


def configs():
    for kind in ('level','d1','D12','mixed'):
        yield kind,-1,'none'
        for k,event in product(range(6) if kind in ('level','d1') else [0], EVENTS):
            yield kind,k,event


def extra():
    for kind in ('d1','D12','mixed'):
        for k in (range(6) if kind=='d1' else [0]):
            for event in ('fraction','fraction+pulse','fraction+decay','fraction+ramp'):
                yield kind,k,event
            for event in EVENTS+('fraction','fraction+pulse','fraction+decay','fraction+ramp'):
                yield kind,k,event+':cal'


def inputs(train, cal, cfg):
    kind,k,event = cfg
    z = np.log1p(train)
    w = pipe.transform(z,kind)
    x = design(cal,train.index[-1],kind,k,event).loc[w.index[0]:]
    return z,w,x


def scan(monthly, progress=print):
    rows = []
    for i,cfg in enumerate(list(configs())+list(extra())):
        kind,k,event = cfg
        if i%10==0:
            progress(f'{i} · {kind} K{k} {event}')
        for n in (80,104):
            z,w,x = inputs(monthly[COLS].iloc[:n],monthly[CAL].iloc[:n],cfg)
            st = mv.input_stationarity(w,x)
            s = {name+key:float(st.loc[c,key]) for c,name in zip(COLS,NAMES) for key in ('ADF p','KPSS p')}
            for (p,lags),q in product(LAGS, (0,1,2)):
                fam = 'VAR'+('MA' if q else '')+('X' if k>=0 else '')
                key = f'{fam} {kind} p{p}'+('+12' if 12 in lags else '')+f' K{k} {event}'
                if q==2:
                    key += ' scalarMA'
                d = dict(model=key,family=fam,kind=kind,k=k,event=event,p=p,s12=12 in lags,ma_type=q,n=n,
                         stationary=bool(st['정상'].all()),passed=False,**s)
                rows.append(d)
                try:
                    _,ma,e,ar = estimate(w.to_numpy(),x.to_numpy(),lags,q)
                    tests = diagnostics(e,len(lags),q)
                    d.update(AR=ar,MA=max(abs(ma)),**tests)
                    fails = [key for key,v in tests.items() if not v>=.05]
                    if not d['stationary']:
                        fails.append('ADF/KPSS')
                    if not ar<LIMIT or not d['MA']<LIMIT:
                        fails.append('roots')
                    d.update(passed=not fails,reason=','.join(fails))
                except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                    d['reason'] = str(exc)
    return pd.DataFrame(rows)


def summary(audit):
    """Intersect both fits, including failures. No p-value averaging."""
    if audit.duplicated(['model','n']).any():
        raise ValueError('중복 적합')
    by = audit.pivot(index=['family','model'],columns='n',values='passed')
    if set(by.columns)!={80,104} or by.isna().any().any():
        raise ValueError('80·104개월 진단 누락')
    counts = by.rename(columns={80:'pass80',104:'pass104'})
    counts['both'] = by.all(axis=1)
    counts['total'] = 1
    return counts.groupby(level=0).sum(), counts.index.get_level_values('model')[counts.both].tolist()


def predict(train,cal,row):
    if len(cal)!=len(train)+24 or not train.index.equals(cal.index[:len(train)]):
        raise ValueError('원점 또는 달력 길이 오류')
    z,w,x = inputs(train,cal,(row.kind,row.k,row.event))
    lags = tuple(range(1,row.p+1))+((12,) if row.s12 else ())
    a,theta,e,ar = estimate(w.to_numpy(),x.loc[w.index].to_numpy(),lags,row.ma_type)
    if not ar<LIMIT or not max(abs(theta))<LIMIT:
        raise ValueError('unstable')
    hist = list(w.to_numpy())
    for i,xf in enumerate(x.iloc[-24:].to_numpy()):
        design_row = np.concatenate(([1.],xf,*[hist[-j] for j in lags]))
        hist.append(design_row@a+(theta*e[-1] if i==0 else 0.))
    level = np.expm1(pipe.restore(np.array(hist[-24:]),z,row.kind))
    if not np.isfinite(level).all() or (level<0).any():
        raise ValueError('invalid forecast')
    return pd.DataFrame(level,index=cal.index[-24:],columns=COLS)


def evaluate(monthly,audit):
    """Diagnostics use at most 104 months. Freeze validation winners before test scoring."""
    counts, eligible = summary(audit)
    scores, errors, picks = [], [], []
    def score(row,n):
        train = monthly[COLS].iloc[:n]
        pred = predict(train,monthly[CAL].iloc[:n+24],row)
        block = []
        for c,name in zip(COLS,NAMES):
            result = nt.metrics(monthly[c].iloc[n:n+24],pred[c],train[c],m=12)
            if not np.isfinite(result['MASE']):
                raise ValueError('MASE')
            result['n_obs'] = result.pop('n',24)
            block.append(dict(model=row.model,family=row.family,n=n,disease=name,**result))
        return block
    for family in counts.index:
        ranked = []
        group = audit[(audit.family==family)&(audit.n==80)&audit.model.isin(eligible)]
        for row in group.itertuples():
            try:
                cv = [score(row,n) for n in (80,56,68)]
                scores.extend(item for block in cv for item in block)
                means = [np.mean([v['MASE'] for v in block]) for block in cv]
                ranked.append((means[0],np.mean(means),row.model,row))
            except (ValueError,np.linalg.LinAlgError,ArithmeticError) as exc:
                errors.append(dict(model=row.model,stage='CV',reason=str(exc)))
        if ranked:
            valid,rolling,key,row = min(ranked)
            picks.append(dict(family=family,model=key,validation=valid,rolling=rolling))
            try:
                scores.extend(score(row,104))
            except (ValueError,np.linalg.LinAlgError,ArithmeticError) as exc:
                errors.append(dict(model=row.model,stage='test',reason=str(exc)))
    return dict(counts=counts.reset_index(),
                selected=pd.DataFrame(picks,columns=['family','model','validation','rolling']),
                scores=pd.DataFrame(scores,columns=['model','family','n','disease','MAE','RMSE','WAPE(%)','MASE','n_obs']),
                errors=pd.DataFrame(errors,columns=['model','stage','reason']))


def baseline_mc(monthly, repeats=999, seed=20261220):
    """Fixed VARX(1), conditional parametric bootstrap. No changes to eligibility."""
    rng = np.random.default_rng(seed)
    results = []
    for n in (80,104):
        _,w,x = inputs(monthly[COLS].iloc[:n],monthly[CAL].iloc[:n],('d1',4,'step'))
        y,x = w.to_numpy(),x.to_numpy()
        beta,_,res,_ = estimate(y,x,(1,),0)
        observed = diagnostics(res,1,0)
        cov = res.T@res/len(res)
        fixed = np.column_stack([np.ones(len(res)),x[1:]])@beta[:-4]
        count = {h:0 for h in ('Port12','Port24')}
        for _ in range(repeats):
            series = np.empty_like(y)
            series[0] = y[0]
            shocks = rng.multivariate_normal(np.zeros(4),cov,len(res))
            for t,v in enumerate(fixed+shocks):
                series[t+1] = v+series[t]@beta[-4:]
            _,_,err,_ = estimate(series,x,(1,),0)
            sim = diagnostics(err,1,0)
            for h in count:
                # Same df per replicate. A smaller tail probability means a larger statistic.
                count[h] += int(sim[h]<=observed[h])
        for h in count:
            results.append(dict(n=n,test=h,asymptotic=observed[h],mc=(1+count[h])/(1+repeats),
                                exceedances=count[h],repeats=repeats,seed=seed))
    return pd.DataFrame(results)
