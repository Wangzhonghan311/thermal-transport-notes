"""Integer polynomial checks. y=omega^2 in the displacement basis.
The modular gcd certificates are algebraic, not sampling at frequencies."""
from itertools import product
from functools import lru_cache
from math import gcd
def trim(t):
    t=list(t)
    while len(t)>0 and not t[-1]: t.pop()
    return tuple(t)
def add(a,b):
    t=[0]*max(len(a),len(b))
    for j,x in enumerate(a):t[j]+=x
    for j,x in enumerate(b):t[j]+=x
    return trim(t)
def neg(a):return tuple(-x for x in a)
def sub(a,b):return add(a,neg(b))
def mul(a,b):
    if not a or not b:return ()
    t=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):t[i+j]+=x*y
    return trim(t)
def pmul(*a):
    v=(1,)
    for x in a:v=mul(v,x)
    return v
def times(A,B):
    a,b,c,d=A
    e,f,g,h=B
    return (add(mul(a,e),mul(b,g)),add(mul(a,f),mul(b,h)),
            add(mul(c,e),mul(d,g)),add(mul(c,f),mul(d,h)))
def inv(A):return (A[3],neg(A[1]),neg(A[2]),A[0])
def mm(*seq):
    T=((1,),(),(),(1,))
    for s in seq:T=times(T,s)
    return T
def det(A):return sub(mul(A[0],A[3]),mul(A[1],A[2]))
def trace(A):return add(A[0],A[3])
def bracket(A,B):return tuple(sub(x,y) for x,y in zip(times(A,B),times(B,A)))
def val(a):return next((k for k,x in enumerate(a) if x),10**9)
@lru_cache(None)
def prod_word(w):
    T=mm()
    for m in w:T=times(((2,-m),(-1,),(1,),()),T)
    assert det(T)==(1,)
    return T
def rel(w,v,spacer=()):
    T=prod_word(w)
    S=mm(inv(T),prod_word(v))
    U=mm(prod_word(spacer),T)
    Sp=mm(inv(U),S,U)
    d=trace(S)
    return pmul(d,sub(mul(d,d),(4,)),det(bracket(S,Sp)))
def mod(a,p):return trim(x%p for x in a)
def remainder(a,b,p):
    inv_b=pow(b[-1],-1,p)
    a=list(a)
    while len(a)>=len(b):
        c=inv_b*a[-1]%p;k=len(a)-len(b)
        for j,x in enumerate(b):
            a[k+j]=(a[k+j]-c*x)%p
        while a and a[-1]==0:a.pop()
    return tuple(a)
rows=[]
for w,v in [('12212112','21121221'),('121222111212','212111222121')]:
    p=rel(tuple(map(int,w)),tuple(map(int,v)))
    assert val(p)==13
    rows.append(mod(p[13:],1009))
data=[(len(p)+12,p[0],p[-1]) for p in rows]
assert data==[(102,398,908),(158,338,294)]
print('degree, coefficients at order 13 and at leading order',data)
g,f=rows
degrees=[]
while g:
    degrees.append(len(g)-1)
    f,g=g,remainder(f,g,1009)
assert degrees==list(range(89,-1,-1)) and f==(73,)
print('nonzero divisor degrees',degrees)
print('last divisor',f)
