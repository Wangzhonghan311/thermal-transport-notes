"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from scipy.special import gammaln, zeta
from fractions import Fraction as F

def gibbs():
    # Sum over magnetization classes. Use log1p and centered KL summands.
    p=2.5
    rows=[]
    for d in (8,16,32,64,128,256,512):
        k=np.arange(d+1)
        q=np.exp(gammaln(d+1)-gammaln(k+1)-gammaln(d-k+1)-d*np.log(2))
        q=q/q.sum()
        theta=(3*d)**(-p)
        r=np.outer(q,q)*np.exp(theta*np.outer(2*k-d,2*k-d))
        r/=r.sum()
        w=np.outer(r.sum(1),r.sum(0))
        def kl(a,b):
            # Stable z log z - z + 1, all ratios here are close to one.
            t=(a-b)/b
            return float((b*((1+t)*np.log1p(t)-t)).sum())
        l1=float(abs(r-w).sum())
        d1,d2=kl(r,w),kl(w,r)
        assert l1>=m.exp(-1)*theta*d/3 and min(d1,d2)>=l1**2/2-1e-18
        rows.append([d,l1*d**(p-1),d1*d**(2*p-2),d2*d**(2*p-2)])
    return dict(p=p,scaled_rows=rows,limiting_values=[(2/m.pi)*3**(-p),.5*3**(-2*p)])

if __name__ == "__main__":
    results={"gibbs":gibbs()}
    print(json.dumps(results,indent=2))
