"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from fractions import Fraction as F

def mass():
    # Enumerate actual 72-site cells for each parity and expand the full transfer up to order 4.
    def coeff(a):
        q,r=[1,0,0,0,0],[0]*5
        for j in a:
            r=[0]+[r[t]-j*q[t-1] for t in range(1,5)]
            q=[1]+[q[t]+r[t-1] for t in range(1,5)]
        return r[3],q[4]
    r={}
    for parity in (-1,1):
        rows=[]
        for s in it.product((-1,1),repeat=4):
            if m.prod(s)!=parity:continue
            pre=[(3+v*u)//2 for pair in (s[:2],s[2:]) for u in (1,-1,-1,1,-1,1,1,-1) for v in pair]
            A=['12212112','21121221']
            B=['121222111212','212111222121']
            for rest in it.product(A,A,B,B):
                rows.append(pre+[int(x) for x in ''.join(rest)])
        arr=np.array(rows,dtype=np.int64)
        X=2*arr-3
        # all third-order joint moments for distinct positions by contracting third tensor
        c3=np.einsum('ia,ib,ic->abc',X,X,X,optimize=True)
        if parity==-1: store=(X.sum(0),X.T@X,c3)
        else:
            assert all(np.array_equal(u,v) for u,v in zip(store,(X.sum(0),X.T@X,c3)))
        assert not (X@np.stack([np.arange(72)**i for i in range(3)]).T).any()
        sqsum=int(((X@np.arange(72)**3)**2).sum())
        assert sqsum == 672840*len(X)
        var3=sqsum//len(X)
        assert var3==672840
        vals=list(zip(*(coeff(a) for a in rows)))
        def var(z):
            return F(sum(x*x for x in z),len(z))-F(sum(z),len(z))**2
        r[str(parity)]=[len(X),str(var(vals[0])),str(var(vals[1])),str(F(var3,72*4*36))]
    assert r['-1'][1:3]==['0','169234'] and r['1'][1]=='16'
    return r

if __name__ == "__main__":
    results={"mass":mass()}
    print(json.dumps(results,indent=2))
