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
