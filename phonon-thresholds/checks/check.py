"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from scipy.integrate import quad
from fractions import Fraction as F

def kinetic():
    # Gaussian expectation: H6 fine-tuning, H5 force. Integrate directly.
    E=lambda f:quad(lambda x:m.exp(-x*x/2)*f(x)/m.sqrt(2*m.pi),-13,13,epsabs=1e-12)[0]
    h6=lambda x:x**6-15*x**4+45*x*x-15
    h5=lambda x:x**5-10*x**3+15*x
    first=E(lambda x:(x*x-1)*h6(x))/6
    rate=E(lambda x:h5(x)**2)/2
    # Add the two complex integrands before integrating.
    tests=[]
    for d in [0.03,1,61.37,200]:
        val=quad(lambda x:d*x*x/(1+d*d*x**4)/m.pi,0,np.inf,epsabs=1e-12)[0]
        expected=1/(2*m.sqrt(2*d))
        tests.append(abs(val/expected-1))
    # Same-sign denominators have a bounded integral. Opposite signs diverge.
    # Integral over [-1,1] of (D-ix)^-2 and |D-ix|^-2, respectively.
    sign=[]
    for D in [.1,.01,.001,.0001]:
        same=2/(1+D**2)
        opposite=2*m.atan(1/D)/D
        sign.append([D,same,opposite])
    # Solve the physical momentum and energy equations directly in the 3 vs 5 sector.
    from scipy.optimize import root
    def eq(y):
        k,q,r=y
        a=lambda u:m.sqrt(1+r*r-2*r*m.cos(u))
        return [3*k+5*q-2*m.pi,3*a(k)-5*a(q),m.sin(k)/a(k)+m.sin(q)/a(q)]
    sol=root(eq,[2.6,-.3,.27],tol=1e-12)
    r=sol.x[-1]
    assert max(map(abs,eq(sol.x)))<1e-10 and abs(r-m.sqrt(2/27))<1e-11
    assert abs(first)<1e-10 and abs(rate-60)<1e-10 and max(tests)<1e-9
    return dict(first_order_variance=first,rate=rate,relative_integral_error=max(tests),
                same_and_opposite_signs=sign,threshold_r=r,threshold_delta=r/(1+r*r),
                tail_power_at_z_over_gamma_201=24-201/8)

if __name__ == "__main__":
    results={"kinetic":kinetic()}
    print(json.dumps(results,indent=2))
