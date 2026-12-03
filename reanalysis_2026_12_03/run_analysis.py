"""Rebuild the common risk sample and compare models; keep raw data local."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from models import decompose, fit, design, likelihood

def assign_barns(raw, policy):
    d=raw.rename(columns={'ID':'Agent','Barn':'barn'}).sort_values(['Agent','date'])
    if d.groupby(['Agent','date'])[['LA','RA','NC']].nunique(dropna=False).gt(1).any(axis=None): raise ValueError('conflicting status')
    opts=d.groupby(['Agent','date']).barn.agg(lambda x:tuple(sorted(set(x))))
    a=d.drop_duplicates(['Agent','date']).set_index(['Agent','date']).copy()
    known=opts.map(lambda x:x[0] if len(x)==1 else np.nan)
    candidate=known.groupby(level=0).ffill() if policy=='origin' else known.groupby(level=0).bfill()
    a['barn']=[v if v in o else np.nan for v,o in zip(candidate,opts)]
    a['infected']=(a.LA.eq(1)|a.RA.eq(1)).astype(int)
    return a.reset_index()

def early_sources(d,lead):
    """Hypothetical shedding before observed onset, only contiguous recorded healthy days."""
    out=d.infected.to_numpy().copy()
    for _,g in d.groupby('Agent',sort=False):
        ii=g.index.to_numpy(); y=g.infected.to_numpy(); days=g.date.to_numpy().astype('datetime64[D]').astype(int)
        for k in range(1,len(ii)):
            if y[k]!=1 or y[k-1]!=0 or days[k]-days[k-1]!=1: continue
            for j in range(k-1,max(-1,k-lead-1),-1):
                if y[j]!=0 or days[k]-days[j]!=k-j: break
                out[ii[j]]=1
    return out

def prepare(d,lead,kind):
    dates=pd.date_range(d.date.min(),d.date.max()); agents=np.sort(d.Agent.unique())
    ti=dates.get_indexer(d.date); ai=np.searchsorted(agents,d.Agent); source=early_sources(d,lead)
    groups=[np.ones(len(d),dtype=bool)] if kind=='farm' else [d.barn.eq(b).to_numpy() for b in sorted(d.barn.dropna().unique())]
    bad=np.unique(ti[d.barn.isna()]) if kind=='barn' else np.array([],dtype=int); result=[]
    for mask in groups:
        t=ti[mask]; a=ai[mask]; counts=np.bincount(t,minlength=len(dates)); present=counts>0;present[bad]=False
        I=np.zeros((len(dates),len(agents))); I[t,a]=source[mask]
        result.append((mask,t,a,counts,present,I))
    return result

def read_status(raw,year):
    p=raw/('2023/infected_daily.xlsx' if year==2023 else 'infectious data_NLAS2b.xlsx')
    d=pd.read_excel(p).rename(columns={'ID':'Agent','Barn':'barn'});d['infected']=(d.LA.eq(1)|d.RA.eq(1)).astype(int)
    if not d[['LA','RA']].isin([0,1]).all().all():raise ValueError('invalid status')
    if year==2023:
        good=d.date.eq(pd.Timestamp('2023-02-23')+pd.to_timedelta(d.Tick,unit='min'))
        print('2023 date/tick conflicts omitted:',int((~good).sum()),flush=True);d=d[good].copy()
    else:
        d=assign_barns(d.rename(columns={'Agent':'ID','barn':'Barn'}),'destination')
    assert not d.duplicated(['Agent','date']).any()
    return d.sort_values(['Agent','date']).reset_index(drop=True)

def window(r,e,delay=0,shift=0):
    out=np.full(len(r),np.nan)
    for dt in r.dt.unique():
        w=r[r.dt.eq(dt)];v=np.stack([e.reindex(pd.MultiIndex.from_arrays([w.Agent,w.start+pd.Timedelta(days=i-delay+shift)])).to_numpy() for i in range(dt)],axis=1)
        out[w.index]=np.where(np.isfinite(v).all(axis=1),v.sum(axis=1),np.nan)
    return out

def spatial(p,year):
    d=pd.read_csv(p,float_precision='round_trip').sort_values(['Agent','Tick']);d['date']=pd.to_datetime(d.Date,format='%d-%m-%Y');d=d.rename(columns={'Contamination Load Droplet':'x'})
    assert not d.duplicated(['Agent','date']).any() and not np.isinf(d.x).any() and not d.x.lt(0).any()
    if year==2023:
        g=d.groupby('Agent');v=g.x.diff(); assert not v.lt(0).any(); d['x']=v.where(g.Tick.diff().eq(1440))
    return d.set_index(['Agent','date']).x

def risk(d,year):
    cal=pd.date_range(d.date.min(),d.date.max())
    if year==2023:cal=cal[((cal<=pd.Timestamp('2023-03-17'))&(cal.dayofweek==4))|((cal>=pd.Timestamp('2023-03-22'))&(cal.dayofweek==2))]
    else:cal=cal[cal.dayofweek==3]
    st=d.set_index(['Agent','date']).infected;rows=[];early=0
    for start,end in zip(cal[:-1],cal[1:]):
        dt=(end-start).days;s=d[d.date.eq(start)&d.infected.eq(0)]
        vals=np.stack([st.reindex(pd.MultiIndex.from_arrays([s.Agent,np.repeat(start+pd.Timedelta(days=i),len(s))])).to_numpy() for i in range(dt+1)],axis=1)
        complete=np.isfinite(vals).all(axis=1);valid=complete&(vals[:,:-1]==0).all(axis=1)
        early+=int((complete&~valid).sum());rows.extend((a,start,end,dt,int(y)) for a,y in zip(s.Agent[valid],vals[valid,-1]))
    print(year,'excluded windows with intermediate infected status',early,flush=True)
    return pd.DataFrame(rows,columns=['Agent','start','date','dt','C'])

def run(raw, year, out):
    d=read_status(raw,year) if year==2023 else assign_barns(pd.read_excel(raw/'infectious data_NLAS2b.xlsx'),'origin').sort_values(['Agent','date']).reset_index(drop=True)
    r=risk(d,year); folder=raw/'2023' if year==2023 else raw
    paths={float(p.name.split('_')[1]):p for p in folder.glob('mu_*_agent_exposure.csv')}
    mus=sorted(m for m in paths if .007<=m<=.196)
    if not mus: raise ValueError('no exposure files in analysis grid')
    W={}
    for k in ('farm','barn'):
        groups=prepare(d,0,k)
        for m in mus:
            for init in ('clean','equilibrium'):
                e,_=decompose(d,groups,m,init);W[k,m,init]={c:window(r,e[c]) for c in e}
    for m in mus:W['spatial',m,'file']={'total':window(r,spatial(paths[m],year),shift=1 if year==2023 else 0)}
    keep=np.logical_and.reduce([np.isfinite(v) for w in W.values() for v in w.values()]);rr=r.loc[keep].reset_index(drop=True)
    W={k:{c:v[keep] for c,v in w.items()} for k,w in W.items()}
    y=rr.C.to_numpy();dt=rr.dt.to_numpy(float)
    first=d[d.infected.eq(1)].groupby('Agent').date.min();prev=rr.Agent.map(first).lt(rr.start).to_numpy()
    print(year,'eligible',len(r),r.C.sum(),'common',len(rr),y.sum(),'prior',prev.sum(),y[prev].sum(),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'year':[year],'eligible':[len(r)],'eligible_cases':[int(r.C.sum())],'common':[len(rr)],'cases':[int(y.sum())]}).to_csv(out/f'sample_{year}.csv',index=False)
    if year==2023 or not 0<y.sum()<len(y): return  # insufficient cases in audited 2023 sample
    base=design(dt,prev,history=False);hist=design(dt,prev);_,ll0,_=fit(y,base);_,llh,_=fit(y,hist)
    rows=[];cv=[];date=rr.date.to_numpy();agent=rr.Agent.to_numpy();dates=np.unique(date);cut=dates[2*len(dates)//3]
    agents=np.random.default_rng(20261203).permutation(np.unique(agent));folds=[(f'cow{i}',~np.isin(agent,a),np.isin(agent,a)) for i,a in enumerate(np.array_split(agents,5))]+[('time',date<cut,date>=cut)]
    def record_cv(name,X):
        for split,tr,te in folds:
            b,_,_=fit(y[tr],X[tr]);h=X[te]@b
            cv.append(dict(model=name,split=split,n_train=tr.sum(),cases_train=y[tr].sum(),n_test=te.sum(),cases_test=y[te].sum(),ll=likelihood(y[te],np.ones(te.sum()),h)))
    record_cv('constant',base);record_cv('history',hist)
    for (kind,m,init),w in W.items():
        ext=w.get('external',w['total']);own=w.get('own');models={'history_external' if own is not None else 'history_spatial_total':design(dt,prev,ext),'exposure_plus_background':design(dt,prev,ext,history=False),'history_total':design(dt,prev,w['total'])}
        if own is not None:models.update(history_own=design(dt,prev,own),history_external_own=design(dt,prev,ext,own))
        for name,X in models.items():
            b,ll,err=fit(y,X);rows.append(dict(model=kind,mu=m,init=init,spec=name,ll=ll,lr_vs_history=2*(ll-llh) if name.startswith('history') else np.nan,lr_vs_constant=2*(ll-ll0),kkt=err,coefficients=';'.join(map(str,b))))
            if m==.07 and init in ('clean','file'):record_cv(kind+'_'+name,X)
    pd.DataFrame(rows).to_csv(out/'profiles.csv',index=False);pd.DataFrame(cv).to_csv(out/'holdout.csv',index=False)
    pd.DataFrame({'group':['no prior recorded','prior recorded'],'intervals':[(~prev).sum(),prev.sum()],'cases':[y[~prev].sum(),y[prev].sum()]}).to_csv(out/'history_counts.csv',index=False)
    print('constant',ll0,'history',llh,'history LR',2*(llh-ll0),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--year',type=int,choices=[2023,2024],default=2024);p.add_argument('--out',type=Path,default=Path('local_results'))
    args=p.parse_args();run(args.raw,args.year,args.out)
