"""Aggregate follow-up to supervisor's 7 December PDF comments (private inputs)."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from run_analysis import read_status, risk, prepare, window, spatial
from models import decompose

def aligned_spatial(d,r,x,offsets):
    return np.column_stack([x.reindex(pd.MultiIndex.from_arrays([r.Agent,r.date+pd.Timedelta(days=j)])).to_numpy() for j in offsets])

def main(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    d=read_status(raw,2024);r=risk(d,2024)
    x=spatial(raw/'mu_0.07_agent_exposure.csv',2024)
    offsets=np.arange(-7,8)
    a=aligned_spatial(d,r,x,offsets)
    # Strict same cohort across -7..+7; cases vs noncases on the same assessment dates.
    valid=np.isfinite(a).all(1)
    dates=r.date.to_numpy();case=r.C.to_numpy()==1
    eligible_dates=np.intersect1d(dates[valid&case],dates[valid&~case])
    use=valid&np.isin(dates,eligible_dates)
    cases=use&case;ctrl=use&~case
    # Each week's control proportion is weighted by the number of observed cases that week.
    rows=[]
    for j,off in enumerate(offsets):
        weights=[];vals=[]
        for date in eligible_dates:
            c=cases&(dates==date);z=ctrl&(dates==date)
            weights.append(c.sum());vals.append(np.mean(a[z,j]>0))
        rows.append(dict(offset=off,cases_n=int(cases.sum()),controls_n=int(ctrl.sum()),case_positive=int((a[cases,j]>0).sum()),
            case_positive_fraction=np.mean(a[cases,j]>0),same_date_control_positive_fraction=np.average(vals,weights=weights),
            control_positive=int((a[ctrl,j]>0).sum())))
    pd.DataFrame(rows).to_csv(out/'aligned_event_vs_controls.csv',index=False)
    # Audit all risk intervals' immediate pre/post day, not necessarily the strictly complete cohort above.
    b=aligned_spatial(d,r,x,[-1,0,1])
    good=np.isfinite(b).all(1)
    rows=[]
    for label,sel in [('case',good&case),('noncase',good&~case)]:
        rows.append(dict(group=label,n=int(sel.sum()),positive_previous=int((b[sel,0]>0).sum()),positive_detection=int((b[sel,1]>0).sum()),positive_next=int((b[sel,2]>0).sum()),zero_to_positive=int(((b[sel,1]==0)&(b[sel,2]>0)).sum())))
    pd.DataFrame(rows).to_csv(out/'adjacent_day_audit.csv',index=False)
    # Source decomposition, same intervals with complete farm, barn, and spatial dose.
    E={}
    for kind in ('farm','barn'):
        e,err=decompose(d,prepare(d,0,kind),.07,'clean')
        for col in e:E[f'{kind}_{col}']=window(r,e[col])
    E['spatial']=window(r,x)
    keep=np.logical_and.reduce([np.isfinite(v) for v in E.values()])
    first=d[d.infected.eq(1)].groupby('Agent').date.min()
    prior=r.Agent.map(first).lt(r.start).to_numpy()
    rows=[]
    for group,sel in [('new_detection_prior',keep&case&prior),('new_detection_no_prior',keep&case&~prior),('no_detection_prior',keep&~case&prior),('no_detection_no_prior',keep&~case&~prior),('spatial_zero_detection',keep&case&(E['spatial']==0))]:
        for k,v in E.items():
            rows.append(dict(group=group,exposure=k,n=int(sel.sum()),positive=int((v[sel]>0).sum()),mean=float(v[sel].mean()),median=float(np.median(v[sel]))))
    pd.DataFrame(rows).to_csv(out/'sources_by_history.csv',index=False)
    # Verify raw export comparisons at same animal/calendar date across selected three labels.
    v=pd.concat([spatial(raw/f'mu_{m}_agent_exposure.csv',2024).rename(str(m)) for m in (.007,.07,.196)],axis=1).dropna()
    pd.DataFrame([dict(common_animal_days=len(v),**{f'mean_{m}':v[str(m)].mean() for m in (.007,.07,.196)},fold=v['0.196'].mean()/v['0.007'].mean())]).to_csv(out/'three_export_means.csv',index=False)
    print('strict aligned cases/noncases',cases.sum(),ctrl.sum(),'dates',len(eligible_dates))
    print('adjacent',pd.read_csv(out/'adjacent_day_audit.csv').to_string(index=False))
    print(pd.read_csv(out/'three_export_means.csv').to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,default=Path('local_results/feedback'));a=p.parse_args();main(a.raw,a.out)
