"""Independent algebra check for the sextic vertices.
No trajectory simulation. Compute a Gaussian exponential tilt of the
derivative of true Gibbs Appell observables at the harmonic endpoint.
Compare with explicit ordered Fourier sums, including repeated and zero legs.
"""
import numpy as np
from math import factorial,comb,sqrt
from itertools import combinations
rng=np.random.default_rng(540104)
error={}
def check(label,a,b):
    val=abs(a-b)/max(1.,abs(a),abs(b))
    error.setdefault(label,[]).append(float(val))

for n in (3,4,7,10,23):
    k=2*np.pi*np.arange(n)/n
    z=np.exp(-1j*k[:,None]*np.arange(n)[None,:])/np.sqrt(2*n)
    zx=np.r_[z,z]
    zy=np.r_[np.exp(.5j*k[:,None])*z,-np.exp(.5j*k[:,None])*z]
    b=2*np.sin(k/2)
    nu=np.r_[b,-b]
    for m in (2,5,6,7,9,11):
        cases=([np.arange(m)%(2*n),np.ones(m,dtype=int),np.zeros(m,dtype=int)]
             +[rng.integers(0,2*n,size=m) for _ in range(6)])
        for inputs in cases:
            x,y=rng.normal(size=(2,n))*.64
            zv=zx@x+zy@y
            # At lambda=0, partial_lambda W_m^lambda =
            # (sum partial_x_i^6 /6) W_m^0. Commuting that through the
            # harmonic derivative cancels the order-five contraction in H5.
            # For each i, evaluate (partial_y_i-partial_y_{i+1})
            # prod z_j(x+t e_i,y) on a circle and recover all coefficients.
            pos=np.arange(n)
            g=zy[inputs]-np.roll(zy[inputs],-1,axis=1)
            nodes=np.exp(2j*np.pi*np.arange(16)/16)
            poly=np.zeros((16,n),complex)
            for a,t in enumerate(nodes):
                u=zv[inputs,None]+t*zx[inputs]
                for j in range(m):
                    poly[a]+=g[j]*np.prod(np.delete(u,j,axis=0),axis=0)
            coeff=np.fft.fft(poly,axis=0)/16
            # Fold the ordered q-leg outgoing sum by cyclic convolution
            # of z_++z_- without using the generator formula.
            out=np.zeros(n,complex);out[0]=1.
            waves=zv[:n]+zv[n:]
            powers=[out]
            for q in range(1,6):
                powers.append(sum(waves[j]*np.roll(powers[-1],j) for j in range(n)))
            for p in range(1,min(m,5)+1):
                q=6-p
                site=comb(5,p-1)*factorial(p-1)*np.sum(x**q*coeff[p-1])
                fo=0j
                for ids in combinations(range(m),p):
                    a=inputs[list(ids)]
                    fo+=nu[a].sum()*powers[q][sum(a)%n]*np.prod(zv[np.delete(inputs,list(ids))])
                fo*=1j*factorial(5)/(8*n*n*factorial(q))
                check(f"p={p} q={q}",site,fo)
            # Test root 2->6 directly against tilted Hamilton equations.
            if m==2:
                for h in (np.ones(n),-np.cos(k/2),k,rng.normal(size=n)):
                    if n>7: continue
                    t=zx[:n]@x+zy[:n]@y
                    dt=zy[:n]@(x**5-np.roll(x**5,1))
                    site=2*np.real((h*t.conjugate())@dt)/sqrt(n)
                    # All six possible distinguished legs give equal ordered sums.
                    hv=np.r_[h,h[(-np.arange(n))%n]]
                    fo=-1j/8*np.sum(nu*hv*zv*powers[5][(-np.arange(2*n))%n])/n**2.5
                    check("root 2->6",site,fo)
for name,vals in error.items():
    print(name,len(vals),"max normalized residual",f"{max(vals):.8g}")
assert max(map(max,error.values()))<3.e-10
