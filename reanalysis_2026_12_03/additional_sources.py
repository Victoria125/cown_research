"""Exploratory source, movement and special 2023 export audit.

Clinical states are recorded states, not independent daily examinations.
Same-barn presence is a proxy, not observed transmission. All tables aggregate
data; no animal IDs are exported. No missing dose is set to zero.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_analysis import read_status, risk, spatial, window
from models import fit, design


def daily_contact(d):
    # Avoid assigning a multi-barn cow to a unique barn for direct-contact proxy.
    s=d.copy()
    valid=s.barn.notna()
    totals=s.loc[valid].groupby(['date','barn']).infected.transform('sum')
    out=pd.Series(np.nan,index=s.index)
    out.loc[valid]=totals-s.loc[valid,'infected']
    # Unlocated infected cows could affect any barn's count.
    unknown_days=s.loc[~valid & s.infected.eq(1),'date'].unique()
    out.loc[s.date.isin(unknown_days)]=np.nan
    return pd.Series(out.to_numpy(),index=pd.MultiIndex.from_frame(s[['Agent','date']]))


def report_groups(r, variables, year, scope):
    hist=r.prior.to_numpy(bool); y=r.C.to_numpy()
    rows=[]
    for name,value in variables.items():
        value=np.asarray(value,float)
        for group,mask in [('all',np.ones(len(r),bool)),('no_prior',~hist),('prior',hist)]:
            for category,cond in [('zero',value==0),('positive',value>0),('missing',~np.isfinite(value))]:
                sel=mask&cond
                rows.append(dict(year=year,scope=scope,variable=name,history=group,category=category,n=int(sel.sum()),events=int(y[sel].sum())))
    return rows


def daily_risk(d):
    p=d.groupby('Agent')[['date','infected']].shift()
    sel=d.date.sub(p.date).dt.days.eq(1)&p.infected.eq(0)
    r=d.loc[sel,['Agent','date','infected']].rename(columns={'infected':'C'}).copy()
    r['start']=r.date-pd.Timedelta(days=1);r['dt']=1
    return r.reset_index(drop=True)


def analyse(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    results=[]; fitted=[]; barn_summary=[]; stable_summary=[]
    for year in (2023,2024):
        d=read_status(raw,year)
        # 2024 multi-barn records mark unresolved location; do not infer duration.
        if year==2024:
            orig=pd.read_excel(raw/'infectious data_NLAS2b.xlsx').rename(columns={'ID':'Agent','Barn':'barn'})
            mult=orig.groupby(['Agent','date']).barn.nunique().gt(1)
            idx=pd.MultiIndex.from_frame(d[['Agent','date']])
            d.loc[mult.reindex(idx).to_numpy(),'barn']=np.nan
        d=d.sort_values(['Agent','date']).reset_index(drop=True)
        c=d.groupby('Agent')
        gap=d.date.sub(c.date.shift()).dt.days
        prev=c.barn.shift()
        movement=pd.Series(np.where(gap.eq(1)&prev.notna()&d.barn.notna(),d.barn.ne(prev).astype(float),np.nan),index=pd.MultiIndex.from_frame(d[['Agent','date']]))
        co=daily_contact(d)
        # Counts of other infected recorded cows present in same unambiguous barn.
        first=d.loc[d.infected.eq(1)].groupby('Agent').date.min()
        exp=spatial(raw/('2023/mu_0.070_agent_exposure.csv' if year==2023 else 'mu_0.07_agent_exposure.csv'),year)
        for scope,r in [('daily_recorded_transition',daily_risk(d)),('weekly_strict',risk(d,year))]:
            r['prior']=r.Agent.map(first).lt(r.start)
            variables={'same_barn_infected_other_cow_days':window(r,co),
                       'spatial_total_mu_0.07':window(r,exp,shift=int(year==2023))}
            # movement observed at the start day from the day before, or later in window;
            # excludes detection endpoint, so no use of post-detection movement.
            variables['recorded_pre_detection_movement']=window(r,movement)
            results.extend(report_groups(r,variables,year,scope))
            if year==2024 and scope=='weekly_strict':
                # compare on identical complete intervals; exploratory, not causal.
                keep=np.logical_and.reduce([np.isfinite(x) for x in variables.values()])
                yy=r.C.to_numpy()[keep]; dt=r.dt.to_numpy(float)[keep]; prior=r.prior.to_numpy(bool)[keep]
                xx={k:x[keep] for k,x in variables.items()}
                for label,vs in [('history',[]),('history_contact',[xx['same_barn_infected_other_cow_days']]),('history_spatial',[xx['spatial_total_mu_0.07']]),('history_movement',[xx['recorded_pre_detection_movement']]),('history_all',list(xx.values()))]:
                    b,ll,err=fit(yy,design(dt,prior,*vs))
                    fitted.append(dict(year=year,model=label,n=len(yy),events=int(yy.sum()),ll=ll,coefficients=';'.join(map(str,b)),gradient_error=err))
        # Recorded presence by barn, with multi-barn days separately unassigned.
        for b,s in d.groupby('barn',dropna=False):
            barn_summary.append(dict(year=year,barn=b,recorded_cow_days=len(s),infected_cow_days=int(s.infected.sum()),cows=s.Agent.nunique()))
        if year==2023:
            raw23=raw/'2023'
            ss=pd.read_csv(raw23/'mu_0.595_stable_exposure.csv').sort_values(['Agent','Tick'])
            ss['date']=pd.Timestamp('2023-02-23')+pd.to_timedelta(ss.Tick,unit='min')
            cc=list('abcdef'); g=ss.groupby('Agent')
            steps=g[cc].diff().where(g.Tick.diff().eq(1440),axis=0)
            total=ss[cc].sum(axis=1,min_count=1)
            ref=pd.read_csv(raw23/'mu_0.595_agent_exposure.csv').rename(columns={'Contamination Load Droplet':'total'})
            j=ss[['Agent','Tick']].assign(component_sum=total).merge(ref[['Agent','Tick','total']],on=['Agent','Tick'],validate='one_to_one')
            corr=j[['component_sum','total']].corr().iloc[0,1]
            for col in cc:
                v=steps[col]
                stable_summary.append(dict(component=col,rows=len(ss),level_nonmissing=int(ss[col].notna().sum()),consecutive_increment_known=int(v.notna().sum()),negative_increment=int(v.lt(0).sum()),positive_increment=int(v.gt(0).sum()),sum_correlation_with_total=corr))
            # Require all constituent increments for each regional total.
            for scope,r in [('daily_recorded_transition',daily_risk(d)),('weekly_strict',risk(d,year))]:
                r['prior']=r.Agent.map(first).lt(r.start)
                index=pd.MultiIndex.from_frame(ss[['Agent','date']])
                step_vars={}
                for label,components in [('stable_a_c',list('abc')),('stable_d_f',list('def')),('stable_all_six',cc)]:
                    series=pd.Series(steps[components].sum(axis=1,min_count=len(components)).to_numpy(),index=index)
                    step_vars[label]=window(r,series,shift=1)
                results.extend(report_groups(r,step_vars,year,scope))
            print('2023 stable all six observed:',int(ss[cc].notna().all(axis=1).sum()),'all six consecutive differences:',int(steps.notna().all(axis=1).sum()))
            # Compare daily special export; alignment alternatives kept distinct.
            special=pd.read_csv(raw23/'mu_4.2e-06_agent_exposure.csv')
            special['date']=pd.to_datetime(special.Date,format='%d-%m-%Y')
            v=special.set_index(['Agent','date'])['Contamination Load Droplet']
            r=daily_risk(d);r['prior']=r.Agent.map(first).lt(r.start)
            results.extend(report_groups(r,{'special_mu_start_day':window(r,v),'special_mu_end_day':window(r,v,shift=1)},year,'daily_recorded_transition'))
    pd.DataFrame(results).to_csv(out/'exposure_by_history.csv',index=False)
    pd.DataFrame(fitted).to_csv(out/'same_sample_models_2024.csv',index=False)
    pd.DataFrame(barn_summary).to_csv(out/'barn_recorded_prevalence.csv',index=False)
    pd.DataFrame(stable_summary).to_csv(out/'stable_2023_coverage.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();analyse(a.raw,a.out)
