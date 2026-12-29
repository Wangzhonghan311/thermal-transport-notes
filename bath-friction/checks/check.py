"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from fractions import Fraction as F

def g4():
    # Test the sharp error sign on probability measures with 1 to 5 atoms.
    rng=np.random.default_rng(265)
    err=0.0; frac=0.0;count=0
    for m0 in (1,2,3,4,5):
        z=np.geomspace(.2,5,m0)
        d=np.array([np.prod([(t-q)/(t+q) for q in z if q!=t]) for t in z])
        for t in (.1,.43,1.42,3.4,9):
            b=np.prod((t-z)/(t+z))
            eta=2*b/(1+b*b)
            a=eta*2*z*z/((t*t-z*z)*d)
            for n in range(1,6):
                for _ in range(8):
                    u=10**rng.uniform(-3,3,n)
                    w=rng.dirichlet(np.ones(n))
                    r=lambda y: w@(1/(1+y*y*u))
                    exact=r(t)
                    pred=a@np.array([r(x) for x in z])
                    frac=max(frac,abs(pred/exact-1)/abs(eta))
                    C=np.cos(2*np.arctan(np.outer(z,np.sqrt(u))).sum(0))
                    err=max(err,abs(pred-w@((1-eta*C)/(1+t*t*u))))
                    count+=1
    assert frac<1+1e-9 and err<1e-11
    return dict(cases=count,worst_identity_error=float(err),fraction_of_bound=float(frac))

def damping():
    # Independent approximation: solve the linear-response Poisson equation directly,
    # with Hermite functions in the harmonic reference measure, not the bound witnesses.
    # T=1. psi=y P(x,u)+v Q(x,u), L psi=gamma*u*v.
    from scipy.special import roots_hermitenorm
    from scipy.sparse import diags,kron,eye,bmat,csc_matrix
    from scipy.sparse.linalg import spsolve
    from scipy.optimize import minimize_scalar
    x,w=roots_hermitenorm(96)
    w=w/w.sum()
    rows=[]
    for delta,n in [(0.,8),(.5,10),(.5,16),(.5,22),(.5,30),(.5,38)]:
        D=diags(np.sqrt(np.arange(1,n)),1,shape=(n,n),format='csc')
        X=D+D.T
        V=np.polynomial.hermite_e.hermevander(x,n-1)/np.sqrt([float(m.factorial(i)) for i in range(n)])
        J=V.T@((w*np.sin(m.sqrt(2/3)*x))[:,None]*V)
        J[abs(J)<1e-12]=0
        A=m.sqrt(3)*(kron(D,X)-kron(X,D))-delta*m.sqrt(2)*kron(csc_matrix(J),D)
        N=kron(eye(n),D.T@D)
        I=eye(n*n)
        source=np.zeros(2*n*n);source[n*n+1]=1.
        wp=w*np.exp(delta*np.cos(m.sqrt(2/3)*x))
        average=wp@V/wp.sum()
        def cond(gamma):
            L=A-gamma*N
            M=bmat([[L,-I],[I,L-gamma*I]],format='csc')
            z=spsolve(M,gamma*source)
            Q=z[n*n:].reshape(n,n)
            return gamma*(.5+average@Q[:,1])
        optimum=minimize_scalar(lambda t:-cond(t),method='bounded',bounds=(.6,1.2),options={'xatol':1e-10})
        rows.append([delta,n,float(optimum.x),float(-optimum.fun),float(cond(.89667320005)/(-optimum.fun))])
        if delta==0:
            assert max(abs(cond(t)-t/(2+4*t*t)) for t in [.1,.5,1,3,10])<1e-12
    assert abs(rows[-1][3]-.22369637874)<1e-8
    return rows

if __name__ == "__main__":
    results={"g4":g4(),"damping":damping()}
    print(json.dumps(results,indent=2))
