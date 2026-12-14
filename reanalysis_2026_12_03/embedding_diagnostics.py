"""Small, interpretable numerical embeddings, with held-out 2024 evaluation.

The unit is a cow-risk interval, not a cow ID. PCA is unsupervised; scaling,
PCA and classifiers are fitted inside each training split. No endpoint status
or future information is a feature. Exploratory, not clinical validation.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from run_analysis import read_status, risk, spatial, window
from additional_sources import daily_contact


def features(raw, year):
    d=read_status(raw,year)
    if year==2024:
        orig=pd.read_excel(raw/'infectious data_NLAS2b.xlsx').rename(columns={'ID':'Agent','Barn':'barn'})
        mult=orig.groupby(['Agent','date']).barn.nunique().gt(1)
        d.loc[mult.reindex(pd.MultiIndex.from_frame(d[['Agent','date']])).to_numpy(),'barn']=np.nan
    d=d.sort_values(['Agent','date']).reset_index(drop=True)
    r=risk(d,year)
    idx=pd.MultiIndex.from_frame(d[['Agent','date']])
    g=d.groupby('Agent')
    gap=d.date.sub(g.date.shift()).dt.days
    prev=g.barn.shift()
    mv=pd.Series(np.where(gap.eq(1)&prev.notna()&d.barn.notna(),d.barn.ne(prev).astype(float),np.nan),index=idx)
    # cumulative counts strictly before interval start
    counts=g.infected.cumsum()-d.infected
    prior_days=pd.Series(counts.to_numpy(),index=idx)
    seen=pd.Series(g.cumcount().to_numpy(),index=idx)
    start=pd.MultiIndex.from_frame(r[['Agent','start']])
    exposure=spatial(raw/('2023/mu_0.070_agent_exposure.csv' if year==2023 else 'mu_0.07_agent_exposure.csv'),year)
    X=pd.DataFrame({'prior_positive':(prior_days.reindex(start).to_numpy()>0).astype(float),
                    'prior_positive_days':np.log1p(prior_days.reindex(start).to_numpy()),
                    'prior_recorded_days':np.log1p(seen.reindex(start).to_numpy()),
                    'same_barn_contact':np.log1p(window(r,daily_contact(d))),
                    'spatial_dose':np.log1p(window(r,exposure,shift=int(year==2023))),
                    'recorded_movement':window(r,mv)})
    keep=np.isfinite(X).all(axis=1)
    return r.loc[keep].reset_index(drop=True),X.loc[keep].reset_index(drop=True)


def predict(X,y,train,test,method):
    model=LogisticRegression(C=1.,max_iter=1000)
    if method=='history_only':
        return make_pipeline(StandardScaler(),model).fit(X.loc[train,['prior_positive']],y[train]).predict_proba(X.loc[test,['prior_positive']])[:,1]
    if method=='all_features':
        return make_pipeline(StandardScaler(),model).fit(X.loc[train],y[train]).predict_proba(X.loc[test])[:,1]
    return make_pipeline(StandardScaler(),PCA(n_components=2),model).fit(X.loc[train],y[train]).predict_proba(X.loc[test])[:,1]


def analyse(raw,out):
    out.mkdir(parents=True,exist_ok=True)
    summaries=[]; metrics=[]
    for year in (2023,2024):
        r,X=features(raw,year); y=r.C.to_numpy()
        # Descriptive representation fitted within each year; not used in held-out evaluation.
        pca=PCA(n_components=2).fit(StandardScaler().fit_transform(X))
        for i,col in enumerate(X.columns):
            summaries.append(dict(year=year,n=len(X),events=int(y.sum()),feature=col,pc1_loading=pca.components_[0,i],pc2_loading=pca.components_[1,i],variance_pc1=pca.explained_variance_ratio_[0],variance_pc2=pca.explained_variance_ratio_[1]))
        if year!=2024:continue
        dates=np.sort(r.date.unique()); cut=dates[len(dates)*2//3]
        splits={'grouped_cow_cv':[(tr,te) for tr,te in GroupKFold(n_splits=5).split(X,y,groups=r.Agent)],
                'forward_time':[(np.flatnonzero(r.date.to_numpy()<cut),np.flatnonzero(r.date.to_numpy()>=cut))]}
        for split,folds in splits.items():
            for method in ('history_only','all_features','pca_2d'):
                outp=[];outy=[]
                for tr,te in folds:
                    assert len(set(tr)&set(te))==0
                    if split=='grouped_cow_cv': assert not set(r.Agent.iloc[tr])&set(r.Agent.iloc[te])
                    assert len(np.unique(y[tr]))==2
                    outp.extend(predict(X,y,tr,te,method));outy.extend(y[te])
                yy=np.asarray(outy);pp=np.asarray(outp)
                metrics.append(dict(split=split,method=method,n=len(yy),events=int(yy.sum()),roc_auc=roc_auc_score(yy,pp),average_precision=average_precision_score(yy,pp),log_loss=log_loss(yy,pp)))
    pd.DataFrame(summaries).to_csv(out/'embedding_loadings.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'embedding_holdout.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();analyse(a.raw,a.out)
