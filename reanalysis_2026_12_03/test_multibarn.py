from multibarn_diagnostics import membership_proxies

def test_membership():
    g=[(1,frozenset({60,61}),1),(2,frozenset({60,61}),0),
       (3,frozenset({61}),1),(4,frozenset({62}),0)]
    r={a:(p,w,m) for a,p,w,m in membership_proxies(iter(g))}
    assert r == {1:(1,.5,1),2:(2,1.,1),3:(1,.5,0),4:(0,0.,0)}
    # Cow 1 and cow 2 share both barns, but cow 1 counts once, not twice.
    assert membership_proxies(iter(g[:2]))[1]==(2,1,.5,1)

if __name__=='__main__':test_membership()
