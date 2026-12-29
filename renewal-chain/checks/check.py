"""Companion calculation. See the paper for scope and normalization."""
import math as m
import itertools as it
import json
from collections import Counter
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, zeta
from fractions import Fraction as F

def profile():
    # Check the separate pinned-model alpha=1 prediction by absolute convergence over odd modes and
    # velocity integration, independently of the closed expression.
    rows=[]
    for nu in [.05,1,20]:
        mean=quad(lambda q:m.sin(q)/m.sqrt(nu+2-2*m.cos(q)),0,m.pi,epsabs=1e-13)[0]/m.pi
        partial=8*sum(k**(-3) for k in range(1,30000,2))/m.pi**2*mean
        expected=7*zeta(3,1)*(m.sqrt(nu+4)-m.sqrt(nu))/m.pi**3
        assert abs(partial/expected-1)<1e-8
        rows.append([nu,partial,expected,abs(partial/expected-1)])
    # The power in the diffusive-scale bound vanishes at gamma=2/3.
    return dict(odd_series=rows,freeze_power=[(g,4*g/(2+g)-1) for g in [.5,2/3,.8]])

if __name__ == "__main__":
    results={"profile":profile()}
    print(json.dumps(results,indent=2))
