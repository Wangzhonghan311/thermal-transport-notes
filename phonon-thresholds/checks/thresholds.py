"""Numerical consistency tests for the threshold and phase volume.
The second solver uses constrained energy and velocity equations in
the original high and low wave numbers, not the single angle equation.
No estimate of the thermodynamic limit is attempted here.
"""
from math import pi,cos,sin,sqrt,tan,atan,asin,comb,gamma
import numpy as np
def bisect(f,a,b):
    for _ in range(80):
        m=(a+b)*.5
        if f(m)>0:b=m
        else:a=m
    return (a+b)*.5
def freq(k,r):return np.sqrt((1-r)**2+4*r*np.sin(k/2)**2)
def v(k,r):return r*np.sin(k)/freq(k,r)
def d2(k,r):return (r*np.cos(k)-v(k,r)**2)/freq(k,r)
def low_angle(a,l):return (pi-(l-1)*a)/(l+1)
def original(r,l):
    if l%2: a=b=0.
    else:
        a=bisect(lambda a:v(pi-a,r)-v(low_angle(a,l),r),0.,pi/(l-1))
        b=low_angle(a,l)
    return (l-1)*freq(pi-a,r)-(l+1)*freq(b,r),pi-a,b
def angle(l):
    u=0 if l%2 else bisect(lambda a:l*a-atan(tan(a)/l)-pi/2,0.,pi/2)
    r=1/sqrt(l*l*cos(u)**2+sin(u)**2)
    return r,r*sin(u)
def logdet(A):
    # Scalar Cholesky recurrence, with explicit positivity and finiteness checks.
    n=len(A)
    c=np.zeros_like(A)
    for i in range(n):
        for j in range(i+1):
            value=A[i,j]-np.sum(c[i,:j]*c[j,:j])
            if i==j:
                assert np.isfinite(value) and value>0
                c[i,i]=sqrt(value)
            else:c[i,j]=value/c[j,j]
    ans=2*np.sum(np.log(c.diagonal()))
    assert np.isfinite(ans)
    return ans
errs=[0.]*6
for l in list(range(3,24))+[30,43,64,91]:
    p,q=l-1,l+1
    r,c=angle(l)
    ri=bisect(lambda r:original(r,l)[0],.95/l,1/(l-1))
    E,x,y=original(ri,l)
    points=np.r_[np.full(p,x),np.full(q,-y)]
    sig=np.r_[np.ones(p),-np.ones(q)]
    d=-sig*d2(points,ri)
    assert min(d)>0
    mat=np.diag(d[:-1])+d[-1]
    A,B=sqrt(1-c*c),sqrt(r*r-c*c)
    hp,hm=A*B/(A+B),A*B/(A-B)
    direct=sig@((ri-np.cos(points))/freq(points,ri))
    ld=p*np.log(hp)+q*np.log(hm)+np.log(p/hp+q/hm)
    errors=[abs(E),abs(ri-r),abs(np.sin(points.sum()/2)),max(abs(sig*v(points,ri)-c)),
        abs(direct-2*l*B/r)/(2*l),abs(ld-logdet(mat))]
    assert np.isfinite(errors).all()
    errs=[max(z,e) for z,e in zip(errs,errors)]
    if l<=10:
        m=2*l-1
        area=2*pi**(m/2)/gamma(m/2)
        C=2*comb(2*l,p)*(1 if l%2 else 2)*area*(2*direct)**(m/2-1)/((2*pi)**m*np.exp(ld/2))
        print(f'n={2*l:2} r={ri:.12f} delta={ri/(1+ri*ri):.12f} C={C:.10g} bare power={m/2-1:.1f}')
print('worst: E, r, momentum, common velocity, slope per leg, logdet')
print(*['%.4g'%z for z in errs])
assert max(errs)<2.e-10
assert abs(angle(4)[0]-sqrt(2/27))<1.e-13
