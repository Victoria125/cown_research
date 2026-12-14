"""Exploratory 2024 endpoint model retaining all clinical intervals.
Use spatial dose when complete; otherwise a separately scaled farm or barn
proxy if complete; otherwise clinical history alone. Availability strata have
separate baselines and exposure coefficients. Structural zeros in inactive
design blocks are not imputed physical doses. No causal inference.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from models import decompose,fit
from run_analysis import read_status,prepare,spatial,window
from gap_recovery_diagnostics import assessment_intervals

def analyse(raw,out):
    d=read_status(raw,2024)
    r=assessment_intervals(d,2024)
    dose={'spatial':window(r,spatial(raw/'mu_0.07_agent_exposure.csv',2024))}
    for name in ('farm','barn'):
        e,_=decompose(d,prepare(d,0,name),.07,'clean')
        dose[name]=window(r,e.total)
    dt=r.dt.to_numpy(float);y=r.C.to_numpy()
    prior=r.Agent.map(d[d.infected.eq(1)].groupby('Agent').date.min()).lt(r.start).to_numpy()
    rows=[];models=[]
    for alternative in ('farm','barn'):
        s=np.isfinite(dose['spatial']);a=~s&np.isfinite(dose[alternative]);h=~(s|a)
        assert np.all(s.astype(int)+a.astype(int)+h.astype(int)==1)
        strata={'spatial':s,alternative+'_fallback':a,'clinical_only':h}
        for name,mask in strata.items():
            rows.append(dict(fallback=alternative,stratum=name,intervals=int(mask.sum()),events=int(y[mask].sum()),prior_events=int(y[mask&prior].sum())))
        base=np.column_stack([dt*mask for mask in strata.values()]+[dt*prior])  # shared history effect avoids tiny-stratum saturation
        # Only the measured subset contributes to its corresponding dose coefficient.
        X=np.c_[base,np.where(s,dose['spatial'],0),np.where(a,dose[alternative],0)]
        for label,Z in [('stratified_history',base),('stratified_history_and_dose',X)]:
            b,ll,err=fit(y,Z)
            models.append(dict(fallback=alternative,n=len(y),events=int(y.sum()),model=label,ll=ll,coefficients=';'.join(map(str,b)),gradient_error=err))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(models).to_csv(out/'fits.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();analyse(a.raw,a.out)
