"""Check cancellations in the coefficient bound and sample the the single raising lower-bound region. No external libraries."""
from math import comb, factorial, log, exp, sin, sqrt
from random import Random

def series(nmax,depth):
    d=[[1] for n in range(nmax+depth+4)]
    for k in range(1,depth+1):
        for n in range(1,len(d)-k):
            d[n].append(-sum((n+b)*d[n][l]*d[n+b][k-1-l] for b in (-1,0,1) if n+b>0 for l in range(k)))
    return d

def difference(a,j):
    return sum((-1)**(j-u)*comb(j,u)*a[u] for u in range(j+1))

M=14
d=series(M,M)
for j in range(1,M+1):
    for k in range(j):
        if k<j-1:
            a=[sum((n+u)*d[n+u][k] for u in range(3) if n+u>0) for n in range(j+1)]
            assert difference(a,j)==0
        b=[sum(d[n+1][h]*d[n+2][l]*d[n+3][k-h-l] for h in range(k+1) for l in range(k+1-h)) for n in range(j+1)]
        assert difference(b,j)==0
print('Exact integer series cancel every lower-order term of the coefficient bound through j=14.')

# Only a particular integration subregion of the squared out/in norm ratio.
# c=1.1 fixed is illustrative. Haar normalizations and factorials included.
rng=Random(566)
def weight(angles,delta):
    w=max(map(abs,angles))
    return w,abs(sum(2*sin(q/2) for q in angles))+delta*w

for a in (2**-12,2**-16,2**-20,2**-24):
    delta=a*a; level=log(2/delta)
    inp=out=0.
    samples=20000
    for _ in range(samples):
        q,r=[a*(1+.1*rng.random()) for j in range(2)]
        w,D=weight([q,r,-q-r],delta)
        inp+=factorial(3)*3*w*D
        logt=log(1/(256*a))
        t=64*a*exp(logt*rng.random())
        logv=log(t/(32*a))
        v=8*a*exp(logv*rng.random())
        w,D=weight([q,r,v,t,-q-r-v-t],delta)
        amp=3*abs(2*sin((q+r)/2))/(4*comb(5,2)*1.1**3)
        out+=factorial(5)*w/D*amp**2*(v*t*logv*logt)/(2*3.141592653589793)**2
    print('a=2^%d  sample lower-region quotient *sqrt(delta)/Gamma = %.7g'%(round(log(a,2)),sqrt(out/inp)*a/level))
