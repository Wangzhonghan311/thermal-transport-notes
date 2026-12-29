"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from fractions import Fraction as F

def graph():
    # Dense noncommuting spin graphs, including Hamiltonians on all pairs.
    pauli=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1.])]
    def site(n,i,p):
        return np.kron(np.kron(np.eye(2**i),p),np.eye(2**(n-i-1)))
    rows=[]
    for n in (3,4,5,6):
        x,y,z=[[site(n,i,p) for i in range(n)] for p in pauli]
        H=.23*sum(x)+.14*sum(y)
        for i,j in it.combinations(range(n),2):
            H+=(z[i]@z[j]+.17*x[i]@y[j])/(n-1)
        E,U=np.linalg.eigh(H)
        obs=x+y+z+[z[i]@x[(i+1)%n] for i in range(n)]
        O=U.T.conj()@np.stack(obs)@U
        for beta in (.2,1,4):
            r=np.exp(-beta*(E-E[0]));r/=r.sum()
            mean=np.diagonal(O,axis1=1,axis2=2)@r
            A=O-mean[:,None,None]*np.eye(len(r))
            t=.5*beta*(E[:,None]-E[None,:])
            logmean=np.sqrt(np.outer(r,r))*np.divide(np.sinh(t),t,out=np.ones_like(t),where=t!=0)
            def gram(w):
                return (A.conj()*w).reshape(len(obs),-1)@A.reshape(len(obs),-1).T
            B=gram(logmean);V=gram((r[:,None]+r[None,:])/2)
            mu=float(np.linalg.eigvalsh(B).min())
            slack=float(np.linalg.eigvalsh(V-B).min())
            assert mu>0 and slack>-1e-10
            rows.append([n,beta,mu,slack])
    return rows

if __name__ == "__main__":
    results={"graph":graph()}
    print(json.dumps(results,indent=2))
