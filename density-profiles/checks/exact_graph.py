"""Small rational graph and quadratic-form helper, positive definite minors."""
from fractions import Fraction as F
from math import lcm


def solve(a,b):
    n=len(b)
    z=[]
    for row,rhs in zip(a,b):
        v=list(row)+[rhs]
        k=lcm(*(u.denominator for u in v))
        z.append([int(u*k) for u in v])
    d=1
    for i in range(n):
        e=z[i][i]
        assert e
        for k in range(i+1,n):
            for j in range(i+1,n+1):
                z[k][j],rem=divmod(z[k][j]*e-z[i][j]*z[k][i],d)
                assert rem==0
            z[k][i]=0
        d=e
    y=[0]*n
    for i in reversed(range(n)):
        y[i]=(F(z[i][-1])-sum(u*v for u,v in zip(z[i],y)))/z[i][i]
    return y


def quadratic(m,edges,ground=True):
    """edges (from index, to index, work, weight), -1 means fixed at 0."""
    k=m-int(ground)
    a=[[F() for j in range(k)]for i in range(k)]
    b=[F() for i in range(k)]
    for x,y,w,c in edges:
        for i,sign in ((x,-1),(y,1)):
            if 0<=i<k:
                b[i]-=sign*c*w
                if 0<=x<k:a[i][x]-=sign*c
                if 0<=y<k:a[i][y]+=sign*c
    pot=solve(a,b)+[F()]*(1+int(ground))
    return sum(c*(w+pot[y]-pot[x])**2 for x,y,w,c in edges),pot
