"""Independent tests of the polynomial identities and the pair-weight cancellation; Python standard library."""
from fractions import Fraction as Q
from math import comb, factorial, pi, sin, cos, log, sqrt
from cmath import exp
from random import Random

def polyadd(*terms):
    r=[0]*max(len(p) for c,p in terms)
    for c,p in terms:
        for j,v in enumerate(p): r[j]+=c*v
    while len(r)>1 and r[-1]==0: r.pop()
    return r

def mx(p,n=1): return [Q(0)]*n+p
def deriv(p): return [j*p[j] for j in range(1,len(p))]
def falling(n,j): return factorial(n)//factorial(n-j) if j<=n else 0
def coeffs(v):
    return [sum((-1)**(j-k)*comb(j,k)*v[k] for k in range(j+1))/factorial(j) for j in range(len(v))]
def test_exact(eps,r1,N):
    # Reconstruct a formal finite recurrence from the exact moment equations,
    # then check derivatives and adjoints as separate polynomial identities.
    rho=[Q(0),r1]
    for n in range(1,N+4):
        rho.append((n/rho[n]-1)/eps-rho[n]-rho[n-1])
    p=[[Q(1)],[Q(0),Q(1)]]
    for n in range(1,N+3): p.append(polyadd((1,mx(p[n])),(-rho[n],p[n-1])))
    a=[(j+1)/rho[j+1] for j in range(N+1)]
    b=[rho[j]*rho[j-1]*rho[j-2] if j>=3 else 0 for j in range(N+1)]
    aa=coeffs([(v-a[0])/eps for v in a])
    bb=coeffs([b[j]/falling(j,3) for j in range(3,N+1)])
    for n in range(N+1):
        assert a[n]==1+eps*sum(rho[n:n+3])
        t=polyadd((1,mx(p[n])),(eps,mx(p[n],3)),(-1,deriv(p[n])))
        assert not any(polyadd((1,t),(-eps,p[n+3]),(-a[n],p[n+1])))
        assert not any(polyadd((1,deriv(p[n])),(-n,p[n-1]),(-eps*b[n],p[n-3])))
        assert sum(aa[j]*falling(n,j) for j in range(n+1))==(a[n]-a[0])/eps and aa[0]==0
        if n>=3: assert sum(bb[j]*falling(n,j+3) for j in range(n-2))==b[n]

for e,r in ((Q(1,6),Q(4,5)),(Q(1,30),Q(19,20)),(Q(1,101),Q(29,30))):
    test_exact(e,r,10)
print('Section 3 rational polynomial and falling-factorial identities pass (3 formal recurrences through order 10)')

rng=Random(63454)
err=0.
for _ in range(12000):
    count=rng.randint(2,9)
    data=[]
    for j in range(count):
        q=rng.uniform(-pi,pi)
        h=1-exp(-1j*q)
        lam=rng.choice([-1,1])*abs(h)
        coeff=1j*lam/h
        data.append((q,coeff,lam))
    S=sum(x[2] for x in data)
    a=sum((exp(-1j*q)-1)*coeff for q,coeff,lam in data)
    b=sum((exp(1j*q)-1)*coeff.conjugate() for q,coeff,lam in data)
    err=max(err,abs(a+1j*S),abs(b-1j*S))
print('Section 4 derivative sums on eigenvectors, max absolute discrepancy %.5g' % err)
assert err<1e-10

# Fixed illustrative quadrature; not a bound or a proof of the two-angle bound.
def pair_sweep(d,n=4096):
    x=[-pi+2*pi*(j+0.5)/n for j in range(n)]
    worst=(0.,None)
    def arc(a): return abs((a+pi)%(2*pi)-pi)
    for p in [0,d,sqrt(d),.5,2.5]:
        a,b=4*sin(p/4),4*cos(p/4)
        ws=[max(arc(p/2+t),arc(p/2-t)) for t in x]
        # Fix the two eigenmode signs before integrating over the torus.
        left=[2*abs(sin((p/2+t)/2)) for t in x]
        right=[2*abs(sin((p/2-t)/2)) for t in x]
        branches=[[u+sg*v for u,v in zip(left,right)] for sg in (1,-1)]
        for z in [0,.8]:
            w=[max(z,k) for k in ws]
            for o in [0,a/2,a,a*(1+d),b,b*(1+d)]:
                oo=ii=0.
                for s in branches:
                    for sign in [1,-1]:
                        ol=il=0.
                        for v,u in zip(w,s):
                            den=abs(o+sign*u)+d*v
                            ol+=v/den
                            il+=u*u/(v*den)
                        oo=max(oo,ol/n)
                        ii=max(ii,il/n)
                metric=d*oo*ii/(log(2/d))
                if metric>worst[0]: worst=metric,(p,z,o)
    return worst
for d in [1/8,1/32,1/128,1/512]:
    score,args=pair_sweep(d)
    print('the two-angle bound sample delta=%g; max delta*O2*I2prime/log=%.5g at p,z,Omega=%s'%(d,score,args))
