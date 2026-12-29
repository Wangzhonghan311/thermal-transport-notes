"""Two independent quadratures for the five-wave rate at K=0.
Truncated approximations only. At positive width use the direct inner-pair
transform as well as integration over time. At zero width we exhibit the
slow convergence of the Fourier series, without treating the tail as known.
"""
import numpy as np
from math import pi,exp,sqrt
from functools import lru_cache
@lru_cache(None)
def sins(n):return np.sin(2*pi*np.arange(n)/n)
def at(t):
    n=1<<int(np.ceil(np.log2(4*t+224)))
    v=(np.fft.rfft(np.cos(2*t*sins(n))).real/n)[::2]
    a=v*v
    b=a*a*v
    return b[0]+2*b[1:-1].sum()+b[-1]

# Direct Haar on three lifted angles and a two-angle integral on the inner two.
def pair(n,d=.4):
    y=sins(n)
    u=pi*np.arange(n)/n
    c=np.cos(u)
    a=np.sin(u)
    d2=(np.arange(n)[:,None]+np.arange(n)[None,:])%n
    sum2=y[:,None]+y[None,:]
    total=0.
    for j in range(n):
        z=(d-2j*(sum2+y[j]))**2
        k=(d2+j)%n
        total+=np.real(1/np.sqrt(z+16*a[k]**2)+1/np.sqrt(z+16*c[k]**2)).sum()
    return 60*total/(n**3)

# Gauss-Legendre integration in time on finite intervals
nodes,weights=np.polynomial.legendre.leggauss(10)
def laplace(d=.4):
    return 60*sum(w*exp(-d*(j+.5+.5*x))*at(j+.5+.5*x)
                  for j in range(96) for x,w in zip(nodes,weights))
target=laplace()
print(f"width 0.4, time quadrature [0,96]  {target:.12f}")
for n in (18,36,72,144,216):
    ans=pair(n)
    print(f"  direct three angles + pair {n:3d}  {ans:.12f}  difference {ans-target:.3g}")
assert abs(ans-target)<1.e-7

# Sampling at h=1/2. Spectrum lies in [-10,10], so the infinite
# trapezoid rule would be exact under the convergence hypotheses
# of Poisson summation. This finite sum neither proves convergence at
# zero width nor includes a tail correction.
h=.5
r=.5*at(0)
for j in range(1,4097):
    r+=at(h*j)
    if j in (16,32,64,128,256,512,1024,2048,4096):
        q=120*h*r
        print(f"zero width cutoff {h*j:7.1f}   partial d {q:.10f}   implied a {1/(2*sqrt(2*q)):.10f}")
