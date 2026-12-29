"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from fractions import Fraction as F

def window():
    # Periodic XX cells with positive weak links. One particle on a ring with twisted boundary.
    # Bloch momentum averaged over equally spaced twists. Energy current u={h,v}/2.
    def response(b,T,nq):
        n=len(b)
        vals=[]
        for angle in np.arange(nq)*2*np.pi/nq:
            f=np.zeros((n,n),complex)
            f[np.arange(n),(np.arange(n)+1)%n]=b
            f[-1,0]*=np.exp(1j*angle)
            h=f+f.T.conj()
            v=1j*(f-f.T.conj())
            u=(h@v+v@h)/2
            e,U=np.linalg.eigh(h)
            x=e[:,None]-e[None,:]
            y=e/64
            # Hyperbolic divided difference of the Fermi function, including exact degeneracies.
            a=x/64
            w=np.divide(np.sinh(a),a,out=np.ones_like(a),where=a!=0)/(4*np.outer(np.cosh(y),np.cosh(y)))
            vals.append((abs(U.T.conj()@u@U)**2*w/(1+(T*x)**2)).sum()/n)
        return float(np.mean(vals))
    def word(gaps):
        return sum(([1.e-5]+[1.]*(g-1) for g in gaps),[])
    def windows(b,W):
        return Counter(tuple((b+b)[i:i+W+1]) for i in range(len(b)))
    rows=[]
    for T in (1,2,4,8):
        W=3*T-1
        b,c=word([5*T,5*T]),word([3*T,7*T])
        assert windows(b,W)==windows(c,W)
        assert windows(b,W+1)!=windows(c,W+1)
        x,y=response(b,T,12),response(c,T,12)
        err=max(abs(x-response(b,T,24)),abs(y-response(c,T,24)))
        ratio=abs(x-y)/(x+y)
        assert err<1e-12 and ratio>1e-4
        rows.append(dict(T=T,W=W,S1=x,S2=y,relative_minimax=ratio,twist_change=err))
    return rows

def window_certificate():
    """Bound the exact infinite periodic responses at T=8, beta=1/32.
    The eigensolver only proposes a witness. All residuals use Python integers."""
    T, scale = 8, 10**12
    eta=F(1,100000)
    def block(n):
        h=np.eye(n,k=1,dtype=int)+np.eye(n,k=-1,dtype=int)
        j=np.eye(n,k=2,dtype=int)-np.eye(n,k=-2,dtype=int)
        e,U=np.linalg.eigh(h)
        f=U@((U.T@j@U)/(1+(T*(e[:,None]-e[None,:]))**2))@U.T
        Y=np.array([[int(round(t*scale)) for t in row] for row in f],dtype=object)
        H=h.astype(object); J=j.astype(object)
        comm=lambda X: H@X-X@H
        r=Y+T*T*comm(comm(Y))-scale*J
        # Error in <J,F> is bounded by ||J||_F ||r||_F / scale.
        rad=m.isqrt(int((J*J).sum()*(r*r).sum()))+1
        c=int((J*Y).sum())
        return F(c-rad,scale),F(c+rad,scale),int(abs(r).max())
    blocks={n:block(n) for n in (24,40,56)}
    def bounds(pair):
        lo,hi=[sum(blocks[n][j] for n in pair)/320 for j in (0,1)]
        # Per-site weight 1/4. 1-tanh^2(x) >= 1-x^2 for |x|<=1/32.
        pad=(T+1)*eta
        return (1-F(1,1024))*(lo-pad),hi+pad
    first,second=bounds([40,40]),bounds([24,56])
    lower=(second[0]-first[1])/(second[0]+first[1])
    assert lower>F(2552,100000)
    return dict(denominator=scale,largest_residual_numerators={n:r[-1] for n,r in blocks.items()},
                bounds_exact=[list(map(str,z)) for z in (first,second)],
                bounds_display=[list(map(float,z)) for z in (first,second)],
                minimax_lower=str(lower),minimax_display=float(lower))

if __name__ == "__main__":
    results={"window":window(),"window_certificate":window_certificate()}
    print(json.dumps(results,indent=2))
