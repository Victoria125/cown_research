"""Preserve multi-barn cow-days as sets, not duplicate clinical outcomes.
Unknown within-day timing: compare possible co-presence and equal allocation
as distinct descriptive proxies, not observed contact or measured dose.
Exact duplicate multiplicity is retained for audit only.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_analysis import read_status, window
from gap_recovery_diagnostics import assessment_intervals, flexible_2023_assessments
from models import design, fit

def membership_proxies(group):
    group = list(group)
    # One row per cow-day; fractional weights sum to one per animal.
    infected = [(a,bs) for a,bs,y in group if y]
    out = []
    for a,bs,y in group:
        if not bs:
            out.append((a,np.nan,np.nan,np.nan));continue
        others = [s for b,s in infected if b!=a]
        if any(not s for s in others):
            out.append((a,np.nan,np.nan,np.nan));continue
        possible = sum(bool(bs & s) for s in others)
        weighted = sum(len(bs & s)/(len(bs)*len(s)) for s in others)
        out.append((a,possible,weighted,int(len(bs)>1)))
    return out

def analyse(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    summary=[]; coverage=[]; fits=[]; pairs=[]
    for year in (2023,2024):
        path=raw/('2023/infected_daily.xlsx' if year==2023 else 'infectious data_NLAS2b.xlsx')
        orig=pd.read_excel(path).rename(columns={'ID':'Agent','Barn':'barn'})
        dup=orig.duplicated()
        d=read_status(raw,year)
        # Keep each distinct location, regardless of which row was used for clinical status.
        sets=orig.groupby(['Agent','date']).barn.agg(lambda s:frozenset(s.dropna()))
        idx=pd.MultiIndex.from_frame(d[['Agent','date']])
        d['barns']=sets.reindex(idx).to_numpy()
        d['multi']=d.barns.map(len).gt(1)
        mult=d[d.multi]
        summary.append(dict(year=year,raw_rows=len(orig),exact_duplicate_extra=int(dup.sum()),
            exact_duplicate_positive_extra=int((dup & (orig.LA.eq(1)|orig.RA.eq(1))).sum()),
            unique_clinical_cow_days=len(d),multi_barn_days=len(mult),multi_barn_cows=mult.Agent.nunique(),
            multi_barn_positive_days=int(mult.infected.sum()),
            multi_barn_positive_cows=mult.loc[mult.infected.eq(1),'Agent'].nunique()))
        for _,s in mult.iterrows():
            pairs.append(dict(year=year,barn_set=';'.join(map(str,sorted(s.barns))),infected=s.infected))
        rows=[]
        for date,g in d.groupby('date'):
            for a,p,w,m in membership_proxies(g[['Agent','barns','infected']].itertuples(index=False,name=None)):
                rows.append((a,date,p,w,m))
        e=pd.DataFrame(rows,columns=['Agent','date','possible','equal_weight','multi']).set_index(['Agent','date'])
        r=assessment_intervals(d,year) if year==2024 else flexible_2023_assessments(d)
        prior=r.Agent.map(d[d.infected.eq(1)].groupby('Agent').date.min()).lt(r.start).to_numpy()
        from additional_sources import daily_contact
        conservative=d.copy();conservative.loc[d.multi,'barn']=np.nan
        ds={k:window(r,e[k].astype(float)) for k in e}
        ds['conservative']=window(r,daily_contact(conservative))
        y=r.C.to_numpy();dt=r.dt.to_numpy(float)
        for k,v in ds.items():
            ok=np.isfinite(v)
            coverage.append(dict(year=year,proxy=k,intervals=len(r),events=int(y.sum()),complete=int(ok.sum()),complete_events=int(y[ok].sum()),positive_intervals=int((v>0).sum()),positive_events=int(y[v>0].sum())))
        for sample,mask in [('expanded_complete',np.isfinite(ds['possible'])&np.isfinite(ds['equal_weight'])),('old_common',np.isfinite(ds['conservative'])&np.isfinite(ds['possible'])&np.isfinite(ds['equal_weight']))]:
            if not mask.any():continue
            for name in ['history','possible','equal_weight']+(['conservative'] if sample=='old_common' else []):
                X=design(dt[mask],prior[mask],*([ds[name][mask]] if name!='history' else []))
                b,ll,err=fit(y[mask],X)
                # Compare information criteria only within the same year/sample.
                n, k = int(mask.sum()), X.shape[1]
                fits.append(dict(year=year,sample=sample,model=name,n=n,events=int(y[mask].sum()),ll=ll,k=k,
                                 aic=2*k-2*ll,bic=k*np.log(n)-2*ll,
                                 coefficients=';'.join(map(str,b)),gradient_error=err))
    pd.DataFrame(summary).to_csv(out/'audit.csv',index=False)
    pp=pd.DataFrame(pairs)
    if len(pp):pp.groupby(['year','barn_set']).infected.agg(['size','sum']).reset_index().to_csv(out/'barn_sets.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    pd.DataFrame(fits).to_csv(out/'fits.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();analyse(a.raw,a.out)
