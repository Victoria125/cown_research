"""Additional pre-meeting sensitivity checks. Outputs aggregate summaries only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from models import fit, design, decompose, likelihood
from run_analysis import read_status, risk, prepare, window, spatial, early_sources
from meeting_diagnostics import environmental_only

def calendar_risk(d, dates, status='infected', min_healthy=1):
    """Require complete clinical observation in the risk interval and k prior healthy assessments."""
    st=d.set_index(['Agent','date'])[status]
    rows=[]
    for j in range(min_healthy-1,len(dates)-1):
        start,end=dates[j:j+2];dt=(end-start).days
        s=d[d.date.eq(start)&d[status].eq(0)]
        def at(date):
            return st.reindex(pd.MultiIndex.from_arrays([s.Agent,np.repeat(date,len(s))])).to_numpy()
        vals=np.stack([at(start+pd.Timedelta(days=i)) for i in range(dt+1)],1)
        ok=np.isfinite(vals).all(1)&(vals[:,:-1]==0).all(1)
        for prev in dates[j-min_healthy+1:j]:
            ok &= at(prev)==0
        rows.extend((agent,start,end,dt,int(y)) for agent,y in zip(s.Agent[ok],vals[ok,-1]))
    return pd.DataFrame(rows,columns=['Agent','start','date','dt','C'])

def recorded_prior(d,r,status='infected'):
    first=d[d[status].eq(1)].groupby('Agent').date.min()
    return r.Agent.map(first).lt(r.start).to_numpy()

def compare(r,doses,prior,week=False):
    """Compare on the intersection, with no silent removal of zero-dose cases."""
    keep=np.logical_and.reduce([np.isfinite(x) for x in doses.values()])
    y=r.C.to_numpy()[keep];dt=r.dt.to_numpy(float)[keep];p=prior[keep]
    if len(y)==0 or not y.any(): return []
    base=design(dt,p,history=False);hist=design(dt,p)
    _,ll0,_=fit(y,base);_,llh,_=fit(y,hist)
    if week:
        wk=pd.get_dummies(r.date[keep],dtype=float).to_numpy()*dt[:,None]
        _,llw,_=fit(y,wk)
    out=[]
    for name,v in doses.items():
        x=v[keep];beta,pure,z=environmental_only(y,x)
        b,ll,_=fit(y,design(dt,p,x,history=False))
        bh,lh,_=fit(y,design(dt,p,x))
        a=dict(model=name,n=len(y),events=int(y.sum()),zero_cases=z,pure_ll=pure,pure_beta=beta,
               baseline_ll=ll0,history_ll=llh,history_gain=2*(llh-ll0),
               gain_background=2*(ll-ll0),gain_history=2*(lh-llh),beta_history=bh[-1])
        if week:
            _,lw,_=fit(y,np.column_stack([wk,x]));a['gain_week']=2*(lw-llw)
        out.append(a)
    return out

def independent_beta(y,x):
    """Solve scalar score equation for environmental-only model independently."""
    y=np.asarray(y);x=np.asarray(x,float)
    if (x[y==1]==0).any(): return np.nan,-np.inf
    if not y.any(): return 0.,0.
    xp=x[y==1];xn=x[y==0].sum()
    if xn==0:return np.inf,0.
    def score(b):
        with np.errstate(over='ignore'): return (xp/np.expm1(b*xp)).sum()-xn
    hi=1./max(x.mean(),1e-15)
    while score(hi)>0: hi*=2
    beta=brentq(score,1e-15/ max(x.max(),1e-15),hi,xtol=1e-15)
    return beta,likelihood(y,np.ones(len(y)),beta*x)

def get_doses(d,r,raw,mu=.07,init='clean',delay=0,lead=0,policy='per_recorded_cow',warmup=7):
    out={}
    for kind in ('farm','barn'):
        g=prepare(d,lead,kind)
        if policy=='undivided_load':
            g=[(m,t,a,np.ones_like(n),p,i) for m,t,a,n,p,i in g]
        e,_=decompose(d,g,mu,init,warmup)
        for c in ('total','external','own'):out[f'{kind}_{c}']=window(r,e[c],delay=delay)
    out['spatial_total']=window(r,spatial(raw/f'mu_{mu}_agent_exposure.csv',2024),delay=delay)
    return out

def main(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    d=read_status(raw,2024);r=risk(d,2024);dates=pd.date_range(d.date.min(),d.date.max(),freq='W-THU')
    pr=recorded_prior(d,r);base=get_doses(d,r,raw)
    # Case definitions and unit of observation; same sample across compared model doses for each endpoint.
    rows=[]
    for status in ('infected','LA','RA'):
        for k in (1,2,3):
            rr=calendar_risk(d,dates,status,k)
            if status=='infected' and k==1:pd.testing.assert_frame_equal(r,rr)
            pv=recorded_prior(d,rr,status)
            ds=get_doses(d,rr,raw)
            for a in compare(rr,ds,pv):
                rows.append(dict(endpoint=status,min_healthy=k,eligible=len(rr),eligible_events=int(rr.C.sum()),**a))
    pd.DataFrame(rows).to_csv(out/'case_definition.csv',index=False)
    print('case definitions complete',flush=True)
    # Compare delays for the exact same receiver intervals and all three exposure models.
    D={f'{kind}_delay_{lag}':x for lag in (0,7,16) for kind,x in get_doses(d,r,raw,delay=lag).items()
       if kind in ('farm_total','barn_total','spatial_total')}
    pd.DataFrame(compare(r,D,pr,week=True)).to_csv(out/'delay_common.csv',index=False)
    print('delays complete',flush=True)
    # Retrospective hypothesis of shedding onset; never treat it as prospective prediction.
    early={f'{kind}_lead_{lead}':x for lead in (0,3,7) for kind,x in get_doses(d,r,raw,lead=lead).items()
           if kind in ('farm_external','barn_external')}
    pd.DataFrame(compare(r,early,pr)).to_csv(out/'source_timing_retrospective.csv',index=False)
    # Structural sensitivity; no claims about true barn area, census or units.
    D={}
    for init,warmup,policy in [('clean',7,'per_recorded_cow'),('equilibrium',7,'per_recorded_cow'),('clean',14,'per_recorded_cow'),('equilibrium',14,'per_recorded_cow'),('clean',7,'undivided_load')]:
        for kind,x in get_doses(d,r,raw,init=init,warmup=warmup,policy=policy).items():
            if kind in ('farm_total','barn_total'):
                D[f'{kind}_{init}_warmup{warmup}_{policy}']=x
    pd.DataFrame(compare(r,D,pr)).to_csv(out/'structural_sensitivity.csv',index=False)
    print('structural sensitivity complete',flush=True)
    # Scale invariance across actual spatial files. Positive support and proportionality diagnostic.
    paths={float(p.name.split('_')[1]):p for p in raw.glob('mu_*_agent_exposure.csv')}
    spatial_d={m:window(r,spatial(p,2024)) for m,p in paths.items() if .007<=m<=.196}
    keep=np.logical_and.reduce([np.isfinite(v) for v in spatial_d.values()])
    ref=spatial_d[.07][keep];yy=r.C.to_numpy()[keep];dd=r.dt.to_numpy(float)[keep]
    rows=[]
    for m,x0 in sorted(spatial_d.items()):
        x=x0[keep];mask=(ref>0)&(x>0);rat=x[mask]/ref[mask]
        slope=np.dot(x,ref)/np.dot(ref,ref)
        _,ll,_=fit(yy,np.c_[dd,x])
        _,ll_scaled,_=fit(yy,np.c_[dd,x/slope])
        rows.append(dict(mu=m,n=len(x),positive_both=int(mask.sum()),zero_support_diff=int(((x==0)!=(ref==0)).sum()),
                         correlation=np.corrcoef(ref,x)[0,1],scale=slope,ratio_median=np.median(rat),ratio_p05=np.quantile(rat,.05),ratio_p95=np.quantile(rat,.95),
                         relative_residual=np.linalg.norm(x-slope*ref)/np.linalg.norm(x),
                         ll=ll,rescaled_ll=ll_scaled))
    pd.DataFrame(rows).to_csv(out/'spatial_proportionality.csv',index=False)
    # Coverage and zero-dose event characterization by clinical history.
    keep=np.logical_and.reduce([np.isfinite(v) for v in base.values()]);rows=[]
    for group,sel in [('all',np.ones(len(r),bool)),('prior_recorded',pr),('no_prior_recorded',~pr)]:
        for name,x in base.items():
            obs=sel&np.isfinite(x)
            rows.append(dict(group=group,model=name,eligible=int(sel.sum()),events=int(r.C[sel].sum()),complete=int(obs.sum()),
                             complete_events=int(r.C[obs].sum()),zero_dose_events=int(r.C[obs&(x==0)].sum()),
                             common=int((sel&keep).sum()),common_events=int(r.C[sel&keep].sum())))
    pd.DataFrame(rows).to_csv(out/'coverage_history.csv',index=False)
    # Descriptive cow-cluster bootstrap for the observed history association.
    # Resample cows (not individual intervals) and keep their repeated observations together.
    boot_rows=[]
    for k in (1,2,3):
        rr=calendar_risk(d,dates,min_healthy=k)
        ss=get_doses(d,rr,raw)
        complete=np.logical_and.reduce([np.isfinite(v) for v in ss.values()])
        rt=rr.loc[complete].copy()
        rt['prior']=recorded_prior(d,rr)[complete]
        rt['n0']=(~rt.prior).astype(int);rt['n1']=rt.prior.astype(int)
        rt['c0']=rt.C*rt.n0;rt['c1']=rt.C*rt.n1
        a=rt.groupby('Agent')[['n0','n1','c0','c1']].sum().to_numpy()
        n0,n1,c0,c1=a.sum(0);rng=np.random.default_rng(20261207)
        draws=a[rng.integers(0,len(a),(2000,len(a)))].sum(1)
        good=(draws[:,0]>0)&(draws[:,1]>0)&(draws[:,2]>0)
        b=draws[good];ratio=b[:,3]/b[:,1]/(b[:,2]/b[:,0])
        boot_rows.append(dict(min_healthy=k,n_no_prior=n0,n_prior=n1,cases_no_prior=c0,cases_prior=c1,
           observed_ratio=(c1/n1)/(c0/n0),bootstrap_valid=int(good.sum()),
           p025=np.quantile(ratio,.025),p975=np.quantile(ratio,.975)))
    pd.DataFrame(boot_rows).to_csv(out/'history_cluster_bootstrap.csv',index=False)
    # Audit raw NC flags against reconstructed transitions at assessment endpoints;
    # NC is a weekly flag, not an independent ground truth.
    clinical=d.set_index(['Agent','date'])
    ix=pd.MultiIndex.from_arrays([r.Agent,r.date])
    nc=clinical.NC.reindex(ix).to_numpy()
    y=r.C.to_numpy()
    pd.DataFrame([dict(eligible=len(r),cases=int(y.sum()),NC_missing=int(pd.isna(nc).sum()),
                      NC_positive=int((nc==1).sum()),NC_disagrees_when_observed=int((~pd.isna(nc)&(nc!=y)).sum()))]).to_csv(out/'clinical_nc_audit.csv',index=False)
    # Zero-dose events: check timing around detection. Post-detection is diagnostic only.
    zs=keep&(y==1)&(base['spatial_total']==0)
    sp=spatial(raw/'mu_0.07_agent_exposure.csv',2024)
    daily=[]
    for offset in (-7,-2,-1,0,1,2,7):
        daily_x=sp.reindex(pd.MultiIndex.from_arrays([r.Agent[zs],r.date[zs]+pd.Timedelta(days=offset)])).to_numpy()
        daily.append(dict(day_relative_to_detection=offset,zero_dose_events=int(zs.sum()),observed=int(np.isfinite(daily_x).sum()),positive=int((daily_x>0).sum())))
    pd.DataFrame(daily).to_csv(out/'zero_event_timing.csv',index=False)
    pd.DataFrame([dict(zero_spatial_events=int(zs.sum()),prior_recorded=int((zs&pr).sum()),
                       positive_farm_external=int((zs&(base['farm_external']>0)).sum()),
                       positive_barn_external=int((zs&(base['barn_external']>0)).sum()),
                       positive_farm_own=int((zs&(base['farm_own']>0)).sum()))]).to_csv(out/'zero_event_sources.csv',index=False)
    # Independent score equation cross-check on farm total.
    x=base['farm_total'][keep];y=r.C.to_numpy()[keep]
    b,ll,_=environmental_only(y,x);b2,ll2=independent_beta(y,x)
    np.testing.assert_allclose([b,ll],[b2,ll2],rtol=1e-6,atol=1e-8)
    print('independent scalar score:',b,b2,ll,ll2,flush=True)
    pd.DataFrame([dict(beta_optimizer=b,beta_score=b2,ll_optimizer=ll,ll_score=ll2)]).to_csv(out/'independent_beta.csv',index=False)
    # 2023: calendar sensitivity, counts only; no fitting based on unconfirmed observation dates.
    d23=read_status(raw,2023);dates=pd.date_range(d23.date.min(),d23.date.max())
    paths23={float(p.name.split('_')[1]):p for p in (raw/'2023').glob('mu_*_agent_exposure.csv')};x=spatial(paths23[.07],2023)
    cal={'provisional':dates[((dates<=pd.Timestamp('2023-03-17'))&(dates.dayofweek==4))|((dates>=pd.Timestamp('2023-03-22'))&(dates.dayofweek==2))]}
    cal.update({f'weekday_{i}':dates[dates.dayofweek==i] for i in range(7)})
    cal['daily_transitions_not_assessments']=dates
    rows=[]
    for name,calendar in cal.items():
        rr=calendar_risk(d23,calendar)
        exp=window(rr,x,shift=1);ok=np.isfinite(exp)
        rows.append(dict(calendar=name,n=len(rr),events=int(rr.C.sum()),complete=int(ok.sum()),complete_events=int(rr.C[ok].sum()),zero_dose_events=int(rr.C[ok&(exp==0)].sum())))
    pd.DataFrame(rows).to_csv(out/'calendar_2023.csv',index=False)
    print('2023 calendar complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,default=Path('local_results'));a=p.parse_args();main(a.raw,a.out)
