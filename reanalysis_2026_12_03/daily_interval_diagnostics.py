"""Daily recorded-status summaries and interval-censored first-detection analysis.

Outputs aggregate tables only. Repeated daily clinical states are not independent
clinical exams. Daily latent probabilities are conditional on the fitted hazard,
not estimates of observed onset dates.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from models import decompose, fit, design, likelihood
from run_analysis import read_status, risk, prepare, spatial


def daily_counts(d):
    d=d.sort_values(['Agent','date']).copy()
    g=d.groupby('Agent')
    gap=d.date.sub(g.date.shift()).dt.days
    for status in ('infected','LA','RA'):
        previous=g[status].shift()
        d[f'{status}_risk']=(gap.eq(1)&previous.eq(0)).astype(int)
        d[f'{status}_new']=(d[f'{status}_risk'].eq(1)&d[status].eq(1)).astype(int)
    d['NC_flag']=d.NC.eq(1).astype(int)
    cols={'recorded_cows':('Agent','size'),'infected_cows':('infected','sum'),
          'NC_flags':('NC_flag','sum')}
    for s in ('infected','LA','RA'):
        cols[f'{s}_at_risk']=(f'{s}_risk','sum')
        cols[f'{s}_new']=(f'{s}_new','sum')
    by_date=d.groupby('date').agg(**cols).reset_index()
    by_date['observed_prevalence']=by_date.infected_cows/by_date.recorded_cows
    d['weekday']=d.date.dt.dayofweek
    by_weekday=d.groupby('weekday').agg(**cols).reset_index()
    return by_date,by_weekday


def endpoint_risk(d):
    """Known healthy start and known end; allow missing intermediate status,
    but exclude any observed intermediate infected status. No missing values imputed."""
    dates=pd.date_range(d.date.min(),d.date.max(),freq='W-THU')
    st=d.set_index(['Agent','date']).infected
    rows=[]
    for start,end in zip(dates[:-1],dates[1:]):
        s=d[d.date.eq(start)&d.infected.eq(0)]
        dt=(end-start).days
        vals=np.stack([st.reindex(pd.MultiIndex.from_arrays(
            [s.Agent,np.repeat(start+pd.Timedelta(days=i),len(s))])).to_numpy() for i in range(dt+1)],1)
        valid=np.isfinite(vals[:,-1])&~(vals[:,:-1]==1).any(1)
        rows.extend((a,start,end,dt,int(y)) for a,y in zip(s.Agent[valid],vals[valid,-1]))
    return pd.DataFrame(rows,columns=['Agent','start','date','dt','C'])


def day_doses(r,e):
    if not r.dt.eq(7).all(): raise ValueError('2024 weekly intervals only')
    return np.column_stack([e.reindex(pd.MultiIndex.from_arrays(
        [r.Agent,r.start+pd.Timedelta(days=i)])).to_numpy() for i in range(7)])


def conditional_first_day(h):
    """P(first event in day j | event in whole interval), daily integrated hazards."""
    h=np.asarray(h,float)
    if h.ndim!=2 or not np.isfinite(h).all() or (h<0).any(): raise ValueError('bad hazard')
    den=-np.expm1(-h.sum(1))
    if (den<=0).any(): raise ValueError('conditional onset undefined at zero total hazard')
    before=np.cumsum(h,axis=1)-h
    unconditional=np.exp(-before)*(-np.expm1(-h))
    return unconditional/den[:,None]


def analyse(raw,out):
    d=read_status(raw,2024)
    strict=risk(d,2024); loose=endpoint_risk(d)
    by_date,by_weekday=daily_counts(d)
    out.mkdir(parents=True,exist_ok=True)
    by_date.to_csv(out/'daily_recorded_status.csv',index=False)
    by_weekday.to_csv(out/'weekday_summary.csv',index=False)
    mu=.07
    exposures={'spatial':spatial(raw/'mu_0.07_agent_exposure.csv',2024)}
    for kind in ('farm','barn'):
        e,_=decompose(d,prepare(d,0,kind),mu,'clean')
        exposures[kind]=e.total
    coverage=[]; fits=[]; timing=[]
    for label,r in [('strict',strict),('endpoint_sensitivity',loose)]:
        day={name:day_doses(r,e) for name,e in exposures.items()}
        ok={name:np.isfinite(x).all(1) for name,x in day.items()}
        common=np.logical_and.reduce(list(ok.values()))
        coverage.append(dict(definition=label,model='clinical',intervals=len(r),events=int(r.C.sum())))
        for name,keep in list(ok.items())+[('common',common)]:
            coverage.append(dict(definition=label,model=name,intervals=int(keep.sum()),events=int(r.C[keep].sum())))
        # Model-specific samples retain more observations, but their raw
        # likelihoods must never be compared across models.
        for sample in ('common','model_specific'):
            for name,all_x in day.items():
                keep=common if sample=='common' else ok[name]
                rr=r[keep].reset_index(drop=True)
                y=rr.C.to_numpy(); dt=rr.dt.to_numpy(float); prior=rr.Agent.map(d[d.infected.eq(1)].groupby("Agent").date.min()).lt(rr.start).to_numpy()
                base=design(dt,prior)
                _,base_ll,_=fit(y,base)
                x=all_x[keep]
                b,ll,err=fit(y,design(dt,prior,x.sum(1)))
                # Day-wise background plus daily dose. Sum is exactly the weekly hazard.
                h=np.where(prior,b[1],b[0])[:,None]+b[2]*x
                np.testing.assert_allclose(h.sum(1),design(dt,prior,x.sum(1))@b,atol=1e-10)
                np.testing.assert_allclose(likelihood(y,np.ones(len(y)),h.sum(1)),ll,atol=1e-8)
                probs=conditional_first_day(h[y==1])
                np.testing.assert_allclose(probs.sum(1),1.,atol=1e-12)
                fits.append(dict(definition=label,sample=sample,model=name,mu=mu,
                    intervals=len(y),events=int(y.sum()),lambda_no_prior=b[0],lambda_prior=b[1],
                    beta=b[2],history_ll=base_ll,interval_ll=ll,
                    gain_over_history=2*(ll-base_ll),gradient_error=err))
                for j,prob in enumerate(probs.mean(0),start=1):
                    timing.append(dict(definition=label,sample=sample,model=name,
                        day_in_interval=j,mean_conditional_probability=prob,events=int(y.sum())))
    pd.DataFrame(coverage).to_csv(out/'interval_coverage.csv',index=False)
    pd.DataFrame(fits).to_csv(out/'interval_model_comparison.csv',index=False)
    pd.DataFrame(timing).to_csv(out/'interval_latent_timing.csv',index=False)
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    print(pd.DataFrame(fits).to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('--out',type=Path,default=Path('local_results/daily_interval'))
    a=p.parse_args()
    analyse(a.raw,a.out)
