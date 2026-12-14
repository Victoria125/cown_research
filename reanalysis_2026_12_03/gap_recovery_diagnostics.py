"""Audit recovery of observed transitions across clinical gaps (both years).
No imputation: clinical endpoints are observed; temporal uncertainty is retained.
Do not treat next-observation intervals as independent clinical examinations.
Raw cow IDs stay local in the event audit; published summary is aggregate.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_analysis import read_status, risk, spatial, window, prepare
from models import decompose, fit, design


def observed_intervals(d,status):
    d=d.sort_values(['Agent','date']).copy()
    g=d.groupby('Agent')
    prev=g[status].shift()
    start=g.date.shift()
    dt=(d.date-start).dt.days
    valid=prev.eq(0)&dt.gt(0)
    return d.loc[valid,['Agent','date',status]].rename(columns={status:'C'}).assign(start=start[valid],dt=dt[valid].astype(int)).reset_index(drop=True)


def assessment_intervals(d,year):
    cal=pd.date_range(d.date.min(),d.date.max())
    if year==2023:
        cal=cal[((cal<=pd.Timestamp('2023-03-17'))&(cal.dayofweek==4))|((cal>=pd.Timestamp('2023-03-22'))&(cal.dayofweek==2))]
    else:cal=cal[cal.dayofweek==3]
    st=d.set_index(['Agent','date']).infected
    rows=[]
    for start,end in zip(cal[:-1],cal[1:]):
        dt=(end-start).days
        s=d[d.date.eq(start)&d.infected.eq(0)]
        vals=np.stack([st.reindex(pd.MultiIndex.from_arrays([s.Agent,np.repeat(start+pd.Timedelta(days=i),len(s))])).to_numpy() for i in range(dt+1)],1)
        valid=np.isfinite(vals[:,-1])&~(vals[:,:-1]==1).any(1)
        rows.extend((a,start,end,dt,int(y)) for a,y in zip(s.Agent[valid],vals[valid,-1]))
    return pd.DataFrame(rows,columns=['Agent','start','date','dt','C'])


def flexible_2023_assessments(d):
    """Provisional calendar: use next day only when exact assessment unavailable.
    Availability, not outcome, chooses date; never fill a missing clinical state.
    """
    dates=pd.date_range(d.date.min(),d.date.max())
    cal=dates[((dates<=pd.Timestamp('2023-03-17'))&(dates.dayofweek==4))|((dates>=pd.Timestamp('2023-03-22'))&(dates.dayofweek==2))]
    rows=[]
    for agent,g in d.groupby('Agent'):
        st=g.set_index('date').infected
        chosen=[t if t in st.index else t+pd.Timedelta(days=1) if t+pd.Timedelta(days=1) in st.index else None for t in cal]
        for a,b in zip(chosen[:-1],chosen[1:]):
            if a is None or b is None or st.loc[a]!=0:continue
            if st[(st.index>=a)&(st.index<b)].eq(1).any():continue
            rows.append((agent,a,b,(b-a).days,int(st.loc[b])))
    return pd.DataFrame(rows,columns=['Agent','start','date','dt','C'])


def analyse(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    counts=[]; coverage=[]; gaps=[]; reasons=[]; initial=[]; missing_exports=[]; fits=[]
    for year in (2023,2024):
        d=read_status(raw,year)
        first=d.sort_values('date').drop_duplicates('Agent')
        initial.append(dict(year=year,first_observed_positive_cows=int(first.infected.sum()),first_observed_positive_feet=int(first.LA.sum()+first.RA.sum())))
        for status in ('infected','LA','RA'):
            r=observed_intervals(d,status)
            for label,mask in [('consecutive',r.dt.eq(1)),('any_observed_gap',r.dt.gt(0)),('added_gap',r.dt.gt(1))]:
                counts.append(dict(year=year,endpoint=status,selection=label,n=int(mask.sum()),events=int(r.loc[mask,'C'].sum())))
            for t in r.loc[r.dt.gt(1)&r.C.eq(1)].itertuples():
                gaps.append(dict(year=year,endpoint=status,agent=t.Agent,start=t.start.date(),end=t.date.date(),days=t.dt))
        esp=spatial(raw/('2023/mu_0.070_agent_exposure.csv' if year==2023 else 'mu_0.07_agent_exposure.csv'),year)
        exposures={'spatial':esp}
        for kind in ('farm','barn'):
            e,_=decompose(d,prepare(d,0,kind),.07,'clean')
            exposures[kind]=e.total
        r=observed_intervals(d,'infected')
        options={'consecutive_descriptive':r[r.dt.eq(1)].reset_index(drop=True),'all_observed_descriptive':r,'assessment_strict':risk(d,year),'assessment_endpoints':assessment_intervals(d,year)}
        if year==2023: options['assessment_forward_one_day']=flexible_2023_assessments(d)
        for label,rr in options.items():
            ds={k:window(rr,v,shift=int(year==2023 and k=='spatial')) for k,v in exposures.items()}
            masks={k:np.isfinite(v) for k,v in ds.items()}
            masks['common']=np.logical_and.reduce(list(masks.values()))
            masks['clinical']=np.ones(len(rr),bool)
            for k,ok in masks.items():
                coverage.append(dict(year=year,selection=label,model=k,n=int(ok.sum()),events=int(rr.C[ok].sum())))
            # Fit only assessment-interval alternatives; daily repeated status is descriptive.
            if label in ('assessment_endpoints','assessment_forward_one_day'):
                first=d[d.infected.eq(1)].groupby('Agent').date.min()
                prev=rr.Agent.map(first).lt(rr.start).to_numpy()
                for sample,mask in [('clinical_all',masks['clinical']),('spatial_complete',masks['spatial'])]:
                    yy=rr.C.to_numpy()[mask]; dt=rr.dt.to_numpy(float)[mask]; prior=prev[mask]
                    for model,xx in [('constant',design(dt,prior,history=False)),('history',design(dt,prior))]+([('history_spatial',design(dt,prior,ds['spatial'][mask]))] if sample=='spatial_complete' else []):
                        b,ll,err=fit(yy,xx)
                        fits.append(dict(year=year,selection=label,sample=sample,n=len(yy),events=int(yy.sum()),model=model,ll=ll,coefficients=';'.join(map(str,b)),gradient_error=err))
            if label in ('all_observed_descriptive','assessment_endpoints','assessment_forward_one_day'):
                for j,t in enumerate(rr.itertuples()):
                    if t.C!=1:continue
                    reasons.append(dict(year=year,selection=label,agent=t.Agent,start=t.start.date(),end=t.date.date(),days=t.dt,spatial_complete=bool(masks['spatial'][j]),farm_complete=bool(masks['farm'][j]),barn_complete=bool(masks['barn'][j]),common=bool(masks['common'][j])))
    # Check every 2024 export, not just the reference mu, for missing event-day keys.
    absent=[v for v in reasons if v['year']==2024 and v['selection']=='assessment_endpoints' and not v['spatial_complete']]
    files=sorted(raw.glob('mu_*_agent_exposure.csv'))
    per_event=[[] for _ in absent]
    for path in files:
        e=pd.read_csv(path,usecols=['Agent','Date'])
        keys=set(zip(e.Agent,pd.to_datetime(e.Date,format='%d-%m-%Y')))
        for j,r in enumerate(absent):
            per_event[j].append(sum((r['agent'],day) in keys for day in pd.date_range(r['start'],periods=r['days'])))
    for r,available in zip(absent,per_event):
        missing_exports.append(dict(agent=r['agent'],start=r['start'],end=r['end'],files=len(files),required_days=r['days'],min_available_days=min(available),max_available_days=max(available)))
    pd.DataFrame(missing_exports).to_csv(out/'missing_spatial_exports_LOCAL.csv',index=False)
    for name,rows in [('counts',counts),('coverage',coverage),('gap_events_LOCAL',gaps),('event_coverage_LOCAL',reasons),('initial_positive',initial),('exploratory_fits',fits)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    print(pd.DataFrame(counts).to_string(index=False))
    print(pd.DataFrame(coverage).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();analyse(a.raw,a.out)
