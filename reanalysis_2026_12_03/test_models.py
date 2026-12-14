import numpy as np

import pytest

from models import fit,design

from models import likelihood,advance,integrate

def test_constant():
    y=np.r_[np.ones(5),np.zeros(95)];X=np.ones((100,1))*7
    b,ll,err=fit(y,X);np.testing.assert_allclose(b,[-np.log(.95)/7],rtol=1e-6);assert err<2e-6

def test_history_group():
    y=np.array([1,0,0,0,1,1,0,0]);p=np.arange(8)>=4;dt=np.full(8,7.);b,ll,_=fit(y,design(dt,p));np.testing.assert_allclose(b,-np.log([.75,.5])/7,rtol=1e-6)

def test_scale():
    y=np.array([0,0,0,1,0,1]);x=np.arange(6.);d=np.ones(6);b,ll,_=fit(y,np.c_[d,x]);c,l2,_=fit(y,np.c_[d,x*50]);np.testing.assert_allclose(ll,l2,atol=1e-8);np.testing.assert_allclose(b[1],50*c[1],rtol=1e-6)

def test_nested():
    y=np.array([0,0,0,1,0,1]);p=np.arange(6)>2;d=np.ones(6);_,a,_=fit(y,design(d,p));_,b,_=fit(y,design(d,p,np.arange(6.)));assert b>=a-1e-8

def test_boundary():
    y=np.array([1,0,0,0]);b,ll,_=fit(y,np.c_[np.ones(4),np.array([0,1,2,3])]);assert b[1]==0

def test_zero_case():
    with pytest.raises(ValueError):fit([1,0],[[0],[1]])

def test_invalid():
    with pytest.raises(ValueError):fit([1,0],[[1],[-1]])

def test_direct_likelihood():
    y=np.array([0,0,0,1,0,1]);X=np.c_[np.ones(6),np.arange(6.)];b,ll,_=fit(y,X);assert abs(ll-likelihood(y,np.ones(6),X@b))<1e-10

def test_time_resolution():
    a,d=advance(0.,1.,.07,1.); b=0.;dose=0.
    for _ in range(1440):
        b,x=advance(b,1.,.07,1/1440);dose+=x
    np.testing.assert_allclose([a,d],[b,dose],rtol=1e-10)
    assert abs(d-1)<1e-12

def test_source_conservation():
    I=np.array([[1.,0.],[0.,1.],[0.,0.]]);p=np.ones(3,bool)
    x=integrate(I,p,.07,"clean",0);t=integrate(I.sum(axis=1,keepdims=True),p,.07,"clean",0)
    np.testing.assert_allclose(x.sum(axis=1),t[:,0])


def test_environmental_only_zero_case_is_not_dropped():
    from meeting_diagnostics import environmental_only
    b,ll,n=environmental_only([1,0,1],[0,2,3])
    assert np.isnan(b) and np.isneginf(ll) and n==1

def test_environmental_only_constant_dose():
    from meeting_diagnostics import environmental_only
    b,ll,n=environmental_only([1,0,0,0],[2,2,2,2])
    np.testing.assert_allclose(b,-np.log(.75)/2,rtol=1e-6)
    assert np.isfinite(ll) and n==0

def test_independent_score_crosscheck():
    from extended_diagnostics import independent_beta
    y=np.array([0,0,1,0,1]);x=np.array([1.,2.,3.,4.,6.])
    b,ll,_=fit(y,x[:,None]);bi,lli=independent_beta(y,x)
    np.testing.assert_allclose([b[0],ll],[bi,lli],rtol=1e-6)

def test_case_definition_requires_recorded_prior_assessment():
    import pandas as pd
    from extended_diagnostics import calendar_risk
    dates=pd.date_range('2024-01-04',periods=22)
    d=pd.DataFrame({'Agent':1,'date':dates,'infected':0})
    d.loc[21,'infected']=1
    cal=dates[::7]
    a=calendar_risk(d,cal,min_healthy=1)
    b=calendar_risk(d,cal,min_healthy=3)
    assert len(a)==3 and len(b)==1 and a.C.sum()==b.C.sum()==1
    d=d[d.date.ne(dates[0])]
    assert calendar_risk(d,cal,min_healthy=3).empty

def test_rare_events_sparse_nonnegative_design():
    n=1500;y=np.zeros(n);y[[10,100,200]]=1
    prior=np.zeros(n,bool);prior[[10,20,30]]=True
    dose=np.zeros(n);dose[[10,20,30,40,50,60]]=1
    X=design(np.full(n,7.),prior,dose)
    b,ll,err=fit(y,X)
    assert np.isfinite(ll) and err<=2e-6 and (b>=0).all()

def test_decay_rate_units_and_no_shedding():
    from models import coeff
    from models import advance
    assert coeff(.196,1)[0]<coeff(.007,1)[0]
    # No source input: survival is independent of the shedding normalization.
    end,_=advance(1.,0.,.07,1)
    np.testing.assert_allclose(end,np.exp(-.07))
    per_minute=coeff(.07/1440,1)[0]
    np.testing.assert_allclose(per_minute**1440,end,rtol=1e-12)

def test_zero_decay_limit():
    from models import coeff
    d,g,q=coeff(0,2)
    np.testing.assert_allclose([d,g,q],[1,2,2])

def test_aligned_spatial_preserves_zero_missing_and_day_order():
    import pandas as pd
    from feedback_diagnostics import aligned_spatial
    day=pd.Timestamp('2024-06-06')
    r=pd.DataFrame({'Agent':[1,2],'date':[day,day]})
    s=pd.Series([0.,3.,2.],index=pd.MultiIndex.from_tuples([(1,day),(1,day+pd.Timedelta(days=1)),(2,day-pd.Timedelta(days=1))]))
    a=aligned_spatial(None,r,s,[-1,0,1])
    np.testing.assert_allclose(a,[[np.nan,0.,3.],[2.,np.nan,np.nan]],equal_nan=True)
