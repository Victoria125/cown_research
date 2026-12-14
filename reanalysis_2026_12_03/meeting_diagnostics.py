"""Aggregate diagnostic checks for the December 8 meeting; no individual records exported."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from models import fit, design, decompose
from run_analysis import read_status, risk, prepare, window, spatial

def environmental_only(y,dose):
    """Preserve all events; zero-dose events are incompatible with this specification."""
    y=np.asarray(y);dose=np.asarray(dose,float)
    if len(y)!=len(dose) or not np.isfinite(dose).all() or (dose<0).any() or not np.isin(y,[0,1]).all():
        raise ValueError('bad data')
    zero_cases=int(y[dose==0].sum())
    if zero_cases:
        return np.nan,-np.inf,zero_cases
    b,ll,_=fit(y,dose[:,None])
    return b[0],ll,zero_cases

def main(raw,out):
    d=read_status(raw,2024)
    r=risk(d,2024)
    paths={float(p.name.split('_')[1]):p for p in raw.glob('mu_*_agent_exposure.csv')}
    mus=sorted(m for m in paths if .007<=m<=.196)
    W={}
    for kind in ('farm','barn'):
        groups=prepare(d,0,kind)
        for m in mus:
            for init in ('clean','equilibrium'):
                e,_=decompose(d,groups,m,init)
                W[kind,m,init]={c:window(r,e[c]) for c in e}
    for m in mus:W['spatial',m,'file']={'total':window(r,spatial(paths[m],2024))}
    keep=np.logical_and.reduce([np.isfinite(v) for w in W.values() for v in w.values()])
    y=r.C.to_numpy();dt=r.dt.to_numpy(float)
    first=d[d.infected.eq(1)].groupby('Agent').date.min()
    prior=r.Agent.map(first).lt(r.start).to_numpy()
    print('coverage',len(r),sum(y),keep.sum(),sum(y[keep]))
    print('excluded:',sum(~keep),'events',sum(y[~keep]),'prior history',sum(prior[~keep]),'events',sum(y[~keep&prior]))
    rows=[]
    for (kind,m,init),w in W.items():
      for sample,sel in [('common',keep),('own_complete',np.logical_and.reduce([np.isfinite(v) for v in w.values()])),('common_no_prior',keep&~prior)]:
       if not sel.any() or not y[sel].any():continue
       yy=y[sel];dd=dt[sel];pp=prior[sel];base=design(dd,pp,history=False)
       _,ll0,_=fit(yy,base)
       for dose_name,dose in w.items():
        xx=dose[sel];zero=(xx==0);zero_cases=int(sum(yy[zero]))
        pure_beta,pure_ll,zero_cases=environmental_only(yy,xx)
        b,ll,_=fit(yy,design(dd,pp,xx,history=False))
        rows.append(dict(kind=kind,mu=m,initial=init,sample=sample,dose=dose_name,n=len(yy),cases=sum(yy),zero_intervals=zero.sum(),zero_cases=zero_cases,pure_ll=pure_ll,pure_beta=pure_beta,background_ll=ll0,with_background_ll=ll,with_background_beta=b[1],gain=2*(ll-ll0)))
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out/'offset_diagnostics.csv',index=False)
    tab=pd.DataFrame(rows)
    print(tab.query('mu==0.07 and dose=="total" and initial!="equilibrium"').to_string(index=False))
    print('common environmental only maxima:')
    print(tab.query('sample=="common" and dose=="total"').sort_values('pure_ll',ascending=False).groupby(['kind','initial']).head(1).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,default=Path('local_results'));a=p.parse_args();main(a.raw,a.out)
