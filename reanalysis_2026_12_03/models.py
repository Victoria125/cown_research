"""Source-resolved environmental dose and clinical-history likelihood; raw data stays local."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint
from scipy.special import xlogy

def coeff(mu,dt):
    if not np.isfinite(mu) or not np.isfinite(dt) or mu<0 or dt<=0: raise ValueError('bad rate/time')
    z=mu*dt
    if z<1e-4:
        g=dt*(1-z/2+z*z/6-z**3/24+z**4/120)
        q=dt*dt*(.5-z/6+z*z/24-z**3/120+z**4/720)
    else:
        g=-np.expm1(-z)/mu; q=(z+np.expm1(-z))/mu**2
    return np.exp(-z),g,q

def advance(B,I,mu,dt=1):
    d,g,q=coeff(mu,dt); phi=1/coeff(mu,1)[2]
    return d*B+g*phi*I,g*B+q*phi*I

def likelihood(k,n,h):
    k=np.asarray(k); n=np.asarray(n); h=np.asarray(h)
    if (h<0).any(): return -np.inf
    return float(np.sum(xlogy(k,-np.expm1(-h))-(n-k)*h))

def integrate(I,present,mu,init,warmup=7):
    I=np.asarray(I,float);present=np.asarray(present,bool)
    if I.ndim!=2 or len(present)!=len(I) or np.any(I<0) or not np.isfinite(I).all():raise ValueError('bad sources')
    if init not in ('clean','equilibrium') or (init=='equilibrium' and mu<=0):raise ValueError('bad initial state')
    decay,g,q=coeff(mu,1);phi=1/q
    B=np.zeros(I.shape[1]);H=np.full_like(I,np.nan);run=0
    for t,ok in enumerate(present):
        if not ok:run=0;continue
        if run==0:B=phi*I[t]/mu if init=='equilibrium' else np.zeros_like(B)
        if run>=warmup:H[t]=g*B+q*phi*I[t]
        B=decay*B+g*phi*I[t];run+=1
    return H

def decompose(d,groups,mu,init,warmup=7):
    out=np.full((len(d),3),np.nan);maxerr=0.
    for mask,t,a,counts,present,I in groups:
        H=integrate(I,present,mu,init,warmup)
        agg=integrate(I.sum(axis=1,keepdims=True),present,mu,init,warmup)[:,0]
        actual=H.sum(axis=1);valid=np.isfinite(actual)
        np.testing.assert_allclose(actual,agg,rtol=2e-13,atol=1e-10,equal_nan=True)
        if valid.any():maxerr=max(maxerr,float(np.max(np.abs(actual[valid]-agg[valid]))))
        own=H[t,a]/counts[t];others=H[t].copy();others[np.arange(len(t)),a]=0
        external=others.sum(axis=1)/counts[t];total=agg[t]/counts[t]
        np.testing.assert_allclose(total,own+external,rtol=2e-13,atol=1e-10,equal_nan=True)
        out[mask]=np.column_stack([total,external,own])
    return pd.DataFrame(out,index=pd.MultiIndex.from_frame(d[['Agent','date']]),columns=['total','external','own']),maxerr

def fit(y,X):
    y=np.asarray(y,float);X=np.asarray(X,float)
    if X.ndim!=2 or len(y)!=len(X) or not np.isfinite(X).all() or (X<0).any() or not np.isin(y,[0,1]).all():raise ValueError('bad input')
    scale=np.maximum(X.mean(axis=0),1e-12);z=X/scale;case=y==1;xc=z[case];neg=z[~case].sum(axis=0)
    if not case.any(): return np.zeros(X.shape[1]),0.,0.
    if (xc.sum(axis=1)==0).any():raise ValueError('case with no hazard support')
    def fg(b):
        h=xc@b
        if (h<=0).any():return 1e100,np.full(len(b),-1e20)
        with np.errstate(over='ignore',divide='ignore'):
            return -np.log(-np.expm1(-h)).sum()+neg@b,neg-xc.T@(1/np.expm1(h))
    init=np.full(z.shape[1],max(y.mean(),1e-6)/z.shape[1]);res=minimize(fg,init,jac=True,bounds=[(0,None)]*len(init),method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-8,'maxiter':2000,'maxls':60})
    def check(candidate):
        val,grad=fg(candidate)
        projected=np.where(candidate>1e-9,grad,np.minimum(grad,0))
        return val,grad,np.max(np.abs(projected))/len(y)
    val,grad,err=check(res.x)
    if not np.isfinite(val) or err>2e-6:
        # Rare events and sparse columns can make L-BFGS-B line search stall
        # at a zero-risk boundary. Preserve positivity of every event hazard
        # and independently check the unconstrained nonnegative KKT conditions.
        def avg_fg(b):
            f,g=fg(b);return f/len(y),g/len(y)
        alt=minimize(avg_fg,init,jac=True,bounds=[(0,None)]*len(init),
            constraints=[LinearConstraint(xc,1e-12,np.inf)],method='SLSQP',
            options={'ftol':1e-13,'maxiter':2000})
        av,ag,ae=check(alt.x)
        if np.isfinite(av) and ae<err:res,val,grad,err=alt,av,ag,ae
    if not np.isfinite(val) or err>2e-6:raise RuntimeError((res.message,err,res.x,grad))
    return res.x/scale,-val,err

def design(dt,prev,*exps,history=True):
    return np.column_stack(([dt*(~prev),dt*prev] if history else [dt])+list(exps))
