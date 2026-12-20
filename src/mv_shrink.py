"""Exploratory small-sample VAR(X) checks. No test outcomes enter the search."""
from itertools import product
import numpy as np
import pandas as pd
import mv_search as ms

FAMILIES = {
    "Sparse": (.01,.03,.07,.15),
    "Bayesian": (.1,1.,10.,50.),
    "Restricted": ("first","pairs"),
    "Regime": (.1,1.,10.,50.),
}
WINDOWS = (80,104)


def prepare(train, cal, cfg):
    _, w, x = ms.inputs(train,cal,cfg)
    phase = (cal.covid_days/cal.n_days >= .5).loc[w.index]
    return w,x.loc[w.index],phase.to_numpy(dtype=float)


def radius(block,lags):
    m = 4*max(lags)
    comp = np.eye(m,k=-4)
    for lag,b in zip(lags,np.split(block,len(lags))):
        comp[:4,4*(lag-1):4*lag] = b.T
    return float(max(abs(np.linalg.eigvals(comp))))


def lasso(a,b,penalty):
    """Cyclic coordinate descent for mean squared loss / 2 plus L1 penalty."""
    scale = np.sqrt(np.mean(a*a,axis=0))
    if np.any(scale<1e-10):
        raise ValueError('constant lag')
    z = a/scale
    gram = z.T@z/len(z)
    rhs = z.T@b/len(z)
    beta = np.zeros_like(rhs)
    for sweep in range(1500):
        for j in range(len(beta)):
            u = rhs[j]-gram[j]@beta+beta[j]
            beta[j] = np.sign(u)*np.maximum(abs(u)-penalty,0.)
        grad = gram@beta-rhs
        kkt = np.where(beta!=0,abs(grad+penalty*np.sign(beta)),np.maximum(abs(grad)-penalty,0.))
        if kkt.max()<1e-7:
            return beta/scale[:,None]
    raise ValueError('L1 convergence')


def fit(y,x,phase,lags,family,param):
    """Conjugate matrix-normal AR prior or L1/zero restrictions, flat calendar terms."""
    h,n = max(lags),len(y)
    d = np.column_stack([np.ones(n-h),x[h:]])
    if np.linalg.matrix_rank(d)!=d.shape[1]:
        raise ValueError('calendar rank')
    scale = y.std(axis=0)
    if np.any(scale<=0):
        raise ValueError('scale')
    v = y/scale
    a = np.column_stack([v[h-j:n-j] for j in lags])
    regime = family=='Regime'
    if regime:
        if len(np.unique(phase[h:]))<2:
            raise ValueError('single regime')
        a = np.column_stack([a,phase[h:,None]*a[:,:4]])
    target = v[h:]
    Q = np.linalg.qr(d,mode='reduced')[0]
    z = a-Q@(Q.T@a)
    b = target-Q@(Q.T@target)
    if family=='Sparse':
        beta = lasso(z,b,float(param))
    elif family=='Restricted':
        beta = np.zeros((z.shape[1],4))
        for i in range(4):
            mask = [(j==i or (param=='first' and lag==1) or
                     (param=='pairs' and i%2==j%2)) for lag in lags for j in range(4)]
            coef,_,rank,_ = np.linalg.lstsq(z[:,mask],b[:,i],rcond=None)
            if rank!=sum(mask):
                raise ValueError('restricted rank')
            beta[mask,i] = coef
    elif family in ('Bayesian','Regime'):
        # Relative prior precision grows with lag. Extra first-lag regime effects
        # have four times the baseline precision.
        weights = np.repeat(list(lags)+([4] if regime else []),4)
        beta = np.linalg.solve(z.T@z+float(param)*np.diag(weights),z.T@b)
    else:
        raise ValueError('family')
    det = np.linalg.lstsq(d,target-a@beta,rcond=None)[0]
    resid = (target-a@beta-d@det)*scale
    beta = beta/np.tile(scale,len(beta)//4)[:,None]*scale
    ar = beta[:4*len(lags)]
    root = radius(ar,lags)
    if regime:
        active = ar.copy()
        active[:4] += beta[-4:]
        root = max(root,radius(active,lags))
    return beta,det*scale,resid,root


def screen(monthly,progress=print):
    if len(monthly)<104:
        raise ValueError('104 months required')
    inputs,rows = [],[]
    for cfg in list(ms.configs())+list(ms.extra()):
        kind,k,event = cfg
        data = {}
        for n in WINDOWS:
            w,x,phase = prepare(monthly[ms.COLS].iloc[:n],monthly[ms.CAL].iloc[:n],cfg)
            st = ms.mv.input_stationarity(w,x)
            inputs.append(dict(kind=kind,k=k,event=event,n=n,passed=bool(st['정상'].all()),
                               **{name+key:float(st.loc[c,key]) for name,c in zip(ms.NAMES,ms.COLS)
                                  for key in ('ADF p','KPSS p')}))
            if inputs[-1]['passed']:
                data[n] = w.to_numpy(),x.to_numpy(),phase
        if len(data)!=2:
            continue
        progress(f'{kind} K{k} {event}')
        for (p,lags),family in product(ms.LAGS,FAMILIES):
            for param in FAMILIES[family]:
                model = f'{family} {kind} K{k} {event} {lags} {param}'
                for n,(y,x,phase) in data.items():
                    rec = dict(model=model,family=family,kind=kind,k=k,event=event,
                               p=p,s12=12 in lags,param=param,n=n,passed=False)
                    rows.append(rec)
                    try:
                        beta,_,e,root = fit(y,x,phase,lags,family,param)
                        diag = ms.diagnostics(e,len(lags)+int(family=='Regime'),0)
                        bad = [key for key,val in diag.items() if not val>=.05]
                        cross = np.count_nonzero(beta*(1-np.tile(np.eye(4),(len(beta)//4,1))))
                        if not cross:
                            bad.append('no cross-lag')
                        if not root<ms.LIMIT:
                            bad.append('roots')
                        rec.update(**diag,AR=root,cross=cross,passed=not bad,reason=','.join(bad))
                    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                        rec['reason'] = str(exc)
    return pd.DataFrame(inputs),pd.DataFrame(rows)


def paired_mc(monthly,repeats=999,seed=20261220):
    """Matched sensitivity check, not a replacement for the original screening rule."""
    rows = []
    for n in WINDOWS:
        w,x,phase = prepare(monthly[ms.COLS].iloc[:n],monthly[ms.CAL].iloc[:n],('d1',4,'step'))
        y,x = w.to_numpy(),x.to_numpy()
        lags = (1,12)
        h = max(lags)
        for family,param in [('Sparse',.03),('Bayesian',10.),('Restricted','pairs'),('Regime',10.)]:
            rng = np.random.default_rng(seed+n)
            r = len(lags)+int(family=='Regime')
            beta,det,e,root = fit(y,x,phase,lags,family,param)
            base = ms.diagnostics(e,r,0)
            if not root<ms.LIMIT:
                raise ValueError('unstable reference')
            fixed = np.column_stack([np.ones(len(e)),x[h:]])@det
            count = dict(Port12=0,Port24=0)
            cov = e.T@e/len(e)
            for _ in range(repeats):
                sim = y.copy()
                noise = rng.multivariate_normal(np.zeros(4),cov,len(e))
                for t,v in enumerate(fixed+noise,h):
                    sim[t] = v+sim[t-1]@beta[:4]+sim[t-12]@beta[4:8]
                    if family=='Regime':
                        sim[t] += phase[t]*(sim[t-1]@beta[8:])
                err = fit(sim,x,phase,lags,family,param)[2]
                stats = ms.diagnostics(err,r,0)
                for key in count:
                    count[key] += int(stats[key]<=base[key])
            for key,val in count.items():
                rows.append(dict(n=n,family=family,param=param,test=key,asymptotic=base[key],
                                 mc=(1+val)/(1+repeats),exceedances=val,repeats=repeats,seed=seed+n))
    return pd.DataFrame(rows)


def batch_errors(y,x,phase,lags,family,param):
    """Replicate the conditional estimator on a batch of simulated histories."""
    h,n = max(lags),y.shape[1]
    d = np.column_stack([np.ones(n-h),x[h:]])
    Q = np.linalg.qr(d,mode='reduced')[0]
    scale = y.std(axis=1,keepdims=True)
    v = y/scale
    a = np.concatenate([v[:,h-j:n-j] for j in lags],axis=2)
    regime = family=='Regime'
    if regime:
        a = np.concatenate([a,phase[None,h:,None]*a[:,:,:4]],axis=2)
    z = a-Q@(Q.T@a)
    b = v[:,h:]-Q@(Q.T@v[:,h:])
    if family=='Restricted':
        beta = np.zeros((len(y),z.shape[2],4))
        for i in range(4):
            mask = [(j==i or (param=='first' and lag==1) or
                     (param=='pairs' and i%2==j%2)) for lag in lags for j in range(4)]
            part = z[:,:,mask]
            tr = part.transpose(0,2,1)
            beta[:,mask,i] = np.linalg.solve(tr@part,tr@b[:,:,i:i+1])[:,:,0]
    elif family=='Sparse':
        sc = np.sqrt(np.mean(z*z,axis=1))
        u = z/sc[:,None,:]
        g = u.transpose(0,2,1)@u/(n-h)
        rhs = u.transpose(0,2,1)@b/(n-h)
        beta = np.zeros_like(rhs)
        for sweep in range(1500):
            for j in range(g.shape[1]):
                vj = rhs[:,j]-(g[:,j:j+1]@beta)[:,0]+beta[:,j]
                beta[:,j] = np.sign(vj)*np.maximum(abs(vj)-float(param),0.)
            grad = g@beta-rhs
            if np.max(np.where(beta!=0,abs(grad+float(param)*np.sign(beta)),
                               np.maximum(abs(grad)-float(param),0.)))<1e-7:
                break
        else:
            raise ValueError('L1 simulation convergence')
        beta = beta/sc[:,:,None]
    else:
        tr = z.transpose(0,2,1)
        weights = np.repeat(list(lags)+([4] if regime else []),4)
        beta = np.linalg.solve(tr@z+float(param)*np.diag(weights),tr@b)
    err = (b-z@beta)*scale
    if not np.isfinite(err).all():
        raise ValueError('non-finite refit')
    return err


def port_stats(e):
    u = e-e.mean(axis=1,keepdims=True)
    n = u.shape[1]
    t = u.transpose(0,2,1)
    z = np.linalg.solve(np.linalg.cholesky(t@u/n),t)
    total = np.zeros(len(e))
    result = {}
    for lag in range(1,25):
        total += ((z[:,:,lag:]@z[:,:,:-lag].transpose(0,2,1))**2).sum((1,2))/(n-lag)
        if lag in (12,24):
            result[lag] = total.copy()
    return result


def sensitivity(monthly,audit,repeats=999,seed=4420,progress=print):
    """Refit all models whose only remaining obstacle can be system whiteness."""
    good = audit.reason.fillna('').str.fullmatch(r'(Port12)?(,?Port24)?') & audit.AR.notna()
    eligible = audit[good].groupby('model').n.nunique()
    chosen = audit[audit.model.isin(eligible.index[eligible==2])]
    results = []
    for row in chosen.itertuples():
        if row.n==80:
            progress(row.model)
        cfg = row.kind,row.k,row.event
        w,x,phase = prepare(monthly[ms.COLS].iloc[:row.n],monthly[ms.CAL].iloc[:row.n],cfg)
        y,x = w.to_numpy(),x.to_numpy()
        lags = tuple(range(1,row.p+1))+((12,) if row.s12 else ())
        h = max(lags)
        beta,det,e,root = fit(y,x,phase,lags,row.family,row.param)
        obs = port_stats(e[None])
        cov = e.T@e/len(e)
        fixed = np.column_stack([np.ones(len(e)),x[h:]])@det
        rng = np.random.default_rng(seed+row.n)
        hits = dict.fromkeys(obs,0)
        for start in range(0,repeats,128):
            size = min(128,repeats-start)
            sim = np.broadcast_to(y,(size,*y.shape)).copy()
            noise = rng.standard_normal((size,*e.shape))@np.linalg.cholesky(cov).T
            for t,v in enumerate(fixed,h):
                sim[:,t] = v+noise[:,t-h]
                for j,lag in enumerate(lags):
                    sim[:,t] += sim[:,t-lag]@beta[4*j:4*j+4]
                if row.family=='Regime':
                    sim[:,t] += phase[t]*(sim[:,t-1]@beta[-4:])
            simulated = port_stats(batch_errors(sim,x,phase,lags,row.family,row.param))
            for lag in hits:
                hits[lag] += int(np.sum(simulated[lag]>=obs[lag]))
        results.append(dict(model=row.model,family=row.family,n=row.n,repeats=repeats,seed=seed+row.n,
                            MC12=(hits[12]+1)/(repeats+1),MC24=(hits[24]+1)/(repeats+1)))
    return pd.DataFrame(results,columns=['model','family','n','repeats','seed','MC12','MC24'])


def validation(monthly,audit,sens):
    """Post-screen descriptive CV. Never use the 104-month origin for scoring."""
    low = sens.groupby('model')[['MC12','MC24']].min().min(axis=1)
    chosen = audit[(audit.n==80)&audit.model.isin(low[low>=.05].index)]
    baseline = dict(kind='d1',k=4,event='step',p=1,s12=False,ma_type=0)
    results = []
    for n in (56,68,80):
        train = monthly[ms.COLS].iloc[:n]
        cal = monthly[ms.CAL].iloc[:n+24]
        def loss(pred):
            return np.mean([ms.nt.metrics(monthly[c].iloc[n:n+24],pred[c],train[c],m=12)['MASE']
                            for c in ms.COLS])
        ref = loss(ms.predict(train,cal,pd.Series(baseline)))
        for row in chosen.itertuples():
            rec = dict(family=row.family,model=row.model,n=n,reference=ref,MASE=np.nan,error='')
            results.append(rec)
            try:
                cfg = row.kind,row.k,row.event
                z,w,x = ms.inputs(train,cal,cfg)
                phase = (cal.covid_days/cal.n_days >= .5).loc[w.index].to_numpy(dtype=float)
                lags = tuple(range(1,row.p+1))+((12,) if row.s12 else ())
                family = row.family
                # If the active regime has not occurred its interaction is identically zero.
                if family=='Regime' and not phase.any():
                    family = 'Bayesian'
                beta,det,_,ar = fit(w.to_numpy(),x.loc[w.index].to_numpy(),phase,lags,family,row.param)
                if not ar<ms.LIMIT:
                    raise ValueError('unstable')
                hist = list(w.to_numpy())
                for xf in x.iloc[-24:].to_numpy():
                    a = [hist[-j] for j in lags]
                    if family=='Regime':
                        a.append(phase[-1]*hist[-1])
                    hist.append(np.r_[1.,xf]@det+np.concatenate(a)@beta)
                pred = np.expm1(ms.pipe.restore(np.array(hist[-24:]),z,row.kind))
                if (pred<0).any() or not np.isfinite(pred).all():
                    raise ValueError('forecast')
                score = loss(pd.DataFrame(pred,index=cal.index[-24:],columns=ms.COLS))
                if not np.isfinite(score):
                    raise ValueError('MASE')
                rec.update(MASE=score)
            except (ValueError,np.linalg.LinAlgError,ArithmeticError) as exc:
                rec.update(error=str(exc))
    return pd.DataFrame(results,columns=['family','model','n','reference','MASE','error'])


def rolling(cv):
    table = cv.pivot(index=['family','model'],columns='n',values='MASE').reindex(columns=[56,68,80])
    table['mean_MASE'] = table.mean(axis=1,skipna=False)
    table['baseline'] = cv.groupby('n').reference.first().mean()
    return table.sort_values('mean_MASE')
