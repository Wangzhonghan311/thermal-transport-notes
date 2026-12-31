"""Finite checks for the resistance peaks. Python 3, standard library only."""
from math import exp, sin, pi
from fractions import Fraction as Q

def peak(m, c, x):
    return 1 / ((x/c)**m + ((1-x)/(1-c))**m)

def check_kernel():
    for c in (Q(1,7), Q(2,5), Q(1,2), Q(5,6)):
        for j in range(21):
            x=Q(j,20)
            for m in range(1,10):
                value=peak(m,c,x)
                assert 0 < value <= 1
                assert value==peak(m,1-c,1-x)
                assert float(value)<=exp(-float(m*abs(x-c)))+1e-15
                if x==c: assert value==Q(1,2)
    print("756 rational peak checks passed")

def target(x):
    return max(0., 1.-4*abs(x-.5))
def profile(m):
    # A(c)=c(1-c)*pi/sin(pi*c), by a beta integral.
    N=64*m
    grid=[(j+.5)/N for j in range(N//4,3*N//4)]
    weights=[m*target(c)*sin(pi*c)/(N*pi*c*(1-c)) for c in grid]
    errors=[]
    for j in range(201):
        x=j/200
        v=sum(w*peak(m,c,x) for w,c in zip(weights,grid))
        errors.append(abs(v-target(x)))
    print("m=%d, 201 points, max absolute error %.6f"%(m,max(errors)))
    return max(errors)

if __name__=='__main__':
    check_kernel()
    errors=[profile(m) for m in [8,16,32,64,128]]
    assert all(a>b for a,b in zip(errors,errors[1:]))
