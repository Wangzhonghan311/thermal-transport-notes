"""Finite precision checks of the nested-box estimator. Only NumPy and Python stdlib."""
import math
import numpy as np
from fractions import Fraction

beta = 1/32

def weight(x, y):
    # Continuous diagonal and near-diagonal. np.sinc cannot be used for sinh.
    z = beta*(x-y)/2
    s = np.ones_like(z)
    np.divide(np.sinh(z), z, out=s, where=z!=0)
    return s/(4*np.cosh(beta*x/2)*np.cosh(beta*y/2))

def poly(x, y, T, l):
    a = np.arcsinh(.25/T)
    # g(z)=1/(2+2 cosh(beta z))
    c = [.25]
    d = [2.]
    t = (x-y)/4
    arg = np.arccos(np.clip(t,-1,1))
    out = np.zeros_like(t)
    H = 1.
    for j in range(2*l-1):
        if j:
            d.append(d[-1]*beta/j)
            c.append(-sum(d[r]*c[j-r] for r in range(2,j+1,2))/4)
            H = x*H+y**j
        if j%2: continue
        m = l-j//2
        out += (c[j]/(j+1))*H*(1-(-1)**m*np.cos(2*m*arg)/np.cosh(2*m*a))
    return out/(1+T*T*(x-y)**2)

def box(b, T, l, direct=False):
    h = np.diag(b,1)+np.diag(b,-1)
    v = h*np.subtract.outer(-np.arange(len(h)), -np.arange(len(h)))
    u = (h@v+v@h)/2  # i omitted, later modulus squared
    x, U = np.linalg.eigh(h)
    y = x[:,None]
    w = weight(x,y)/(1+(T*(x-y))**2) if direct else poly(x,y,T,l)
    return float(np.sum(w*(U.T@u@U)**2))

def average(b,T,l,width,direct=False):
    return np.mean([box(np.resize(np.roll(b,-j),width-1),T,l,direct) for j in range(len(b))])

def check_paths():
    # Balanced two-bond walks. Each factor with u has stride two, with h stride one.
    # Check all nonnegative degree splits through total 10, both orderings.
    peak = 0
    for total in range(11):
        for r in range(total+1):
            states = {(0,0,0)}
            for jump in [1]*r+[2]+[1]*(total-r)+[2]:
                states={(i+t,min(lo,i+t),max(hi,i+t)) for (i,lo,hi) in states for t in (-jump,jump)}
            peak = max(peak, max((hi-lo for i,lo,hi in states if i==0),default=0))
            assert all(2*(hi-lo)<=total+4 for i,lo,hi in states if i==0)
    return peak

def main():
    assert Fraction(2)*Fraction(13,10)/(1-Fraction(13,40))+Fraction(1,3)*Fraction(17,10) < 24*Fraction(24,100)
    print("largest closed span through degree 10",check_paths())
    X=np.linspace(-2,2,71)
    K=weight(X,X[:,None])
    worst=(0,None)
    for T in (1,1.125,2,8,33,1e5):
        for l in (1,2,3,4,5,8,16,26,40):
            exact=K/(1+(T*(X-X[:,None]))**2)
            ratio=float(np.max(abs(poly(X,X[:,None],T,l)/exact-1))*math.exp(2*l*math.asinh(.25/T)))
            if ratio>worst[0]: worst=(ratio,(T,l))
    assert worst[0] < 24
    print("max scalar relative error / exp(-2 l a), T and l",worst)
    err=0
    bset=[[1,1,1,1,1],[1,1,0,1,1,1,1,0],[1,1,1e-5,1,1,1,1,1e-5],[.6,-.75,1,.8,-.2,.91]]
    for b in bset:
        for T in (1,3.25,8):
            for l in (1,2,4,8,16):
                n=l+2
                z=average(b,T,l,n)-average(b,T,l,n-1)
                z2=average(b,T,l,n+7)-average(b,T,l,n+6)
                err=max(err,float(abs(z-z2)))
    print("max difference between two choices of nested box pair",err)
    assert err<3e-12
    for T,l in [(1,16),(1,40),(2,40),(3,55)]:
        b=bset[1]
        exact=(box([1,1],T,l,True)+box([1,1,1,1],T,l,True))/8
        z=average(b,T,l,l+2)-average(b,T,l,l+1)
        bound=24*math.exp(-2*l*math.asinh(.25/T))
        print("T l S_true estimate relative_error proven_upper",T,l,exact,z,abs(z/exact-1),bound)
        assert abs(z/exact-1)<bound
if __name__=='__main__':
    main()
