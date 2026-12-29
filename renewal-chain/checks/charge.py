"""Rational arithmetic. Differentiate the physical bond hamiltonian and charge.
No quadrature, no external library. Check support, Gamma-Gauss averaging and the
weighted energy continuity directly on three finite profiles including weak links.
"""
from fractions import Fraction as F
from collections import Counter
from math import prod
from functools import lru_cache
from random import Random
def add(*args):
    d=Counter()
    for f in args:d.update(f)
    return {k:v for k,v in d.items() if v}
def scale(f,s):return {k:v*s for k,v in f.items() if v*s}
def sub(f,g):return add(f,scale(g,-1))
def mul(f,g):
    d=Counter()
    for u,v in f.items():
        for w,r in g.items():d[tuple(sorted(u+w))]+=v*r
    return {k:v for k,v in d.items() if v}
def deriv(f,field):
    # Apply the product rule to all factors, including repetitions.
    return add(*(mul({w[:i]+w[i+1:]:c},field[t]) for w,c in f.items()
                 for i,t in enumerate(w)))
def var(x,i):return {((x,i),):F(1)}
def u(i):return var('u',i)
def p(i):return var('p',i)
def power(f,r):return {():1} if r==0 else mul(f,power(f,r-1))
one={():F(1)}
@lru_cache(None)
def mom(w,T):
    v=F(1)
    for (kind,_),a in Counter(w).items():
        if kind=="u":v*=prod(1+T*j for j in range(a))
        elif a%2==1:return 0
        else:v*=prod(T*j for j in range(1,a,2))
    return v
def avg(f,T):return sum(c*mom(w,T) for w,c in f.items())
def inner(f,g,T):return avg(mul(f,g),T)
def shift(f,d):return {tuple((k,i+d) for k,i in w):c for w,c in f.items()}
def local(T):
    # u=e^-s, b*V'(s)=b*(1-u). An independent symbol d_i holds
    # each nonlinear force correction in the local charge.
    def d(i):return var('D',i)
    def field(extra):
        e={}
        def b(i):return add(sub(one,u(i)),d(i) if extra else {})
        for i in range(-4,5):
            e['p',i]=sub(b(i),b(i-1))
            e['u',i]=mul(u(i),sub(p(i),p(i+1)))
        return e
    q=add(scale(power(p(0),3),F(1,3)),mul(add(p(0),p(1)),u(0)),
          scale(p(0),-T-2))
    fl=mul(u(0),add(power(p(1),2),u(1),scale(one,-T-2)))
    aq=deriv(q,field(False))
    assert aq==sub(shift(fl,-1),fl)
    delta=add(mul(add(power(p(0),2),scale(one,-T-2)),sub(d(0),d(-1))),
              mul(u(0),sub(d(1),d(-1))))
    assert sub(deriv(q,field(True)),aq)==delta
    j=mul(p(1),sub(u(0),one))
    # Compute finite-range covariance tables without assuming their supports.
    def table(f,g):
        return [inner(f,shift(g,a),T)-avg(f,T)*avg(g,T) for a in range(-4,5)]
    ov=table(j,q)
    assert ov==[0]*4+[T*T]+[0]*4 and sum(table(p(0),q))==0
    assert sum(table(aq,aq))==0
    print("T",T,"j,Q",*ov,"AQ,AQ",*table(aq,aq))
    for l in (32,128,512,2048):
        # Exact tent on the middle half
        g=[max(0,min(4*i-l,3*l-4*i)) for i in range(l)]
        def gram(f):
            a=table(f,f)
            return sum(a[d+4]*sum(g[i]*g[i+d] for i in range(l) if 0<=i+d<l)
                       for d in range(-4,5))/(l*l)
        v=gram(q);w=gram(aq);ov=T*T*sum(g)/l
        print("L",l,"Q2/L, AQ2*L, overlap/L",
              *[round(float(y),9) for y in (v/l,w*l,ov/l)])
        assert v>0 and w>0 and ov>0
for T in (F(1,7),F(2,3),F(3)):local(T)
def geometry(seed):
    gen=Random(seed)
    for r in (1,2,4,7,32):
        for n in (13,109):
            b=[gen.choice([F(1),F(1,3),F(1,10),F(1,1000)]) for _ in range(n)]
            b[-1]=0
            z=[0]
            for i in range(n-1):z.append(0 if b[i]<=F(1,8) else z[-1]+1)
            w=[min(r,a) for a in z]+[0]
            j=[scale(mul(p(i+1),sub(u(i),one)),b[i]) for i in range(n)]
            dE=[]
            for i in range(n):
                def f(a):return scale(sub(one,u(a)),b[a]) if 0<=a<n else {}
                dp=sub(f(i),f(i-1));dr=sub(p(i+1),p(i))
                dE.append(add(mul(p(i),dp),mul(f(i),dr)))
                assert dE[-1]==sub(j[i-1],j[i])
            db=add(*(scale(a,c) for a,c in zip(dE,w)))
            res=add(*(scale(j[i],1+w[i]-w[i+1]) for i in range(n)))
            assert add(db,res)==add(*j)
            for i in range(n-1):
                if b[i]>F(1,8):assert 1+w[i]-w[i+1]==int(z[i]>=r)
                else:assert 1+w[i]-w[i+1]==1+min(r,z[i])
geometry(134)
print("all finite rational checks passed")
