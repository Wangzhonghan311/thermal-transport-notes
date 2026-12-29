"""Exact slow-chain hitting, time elimination, and comparison formulas."""
from fractions import Fraction as F
import itertools as it
def solve(A,B):
    n=len(A)
    m=[list(map(F,a+b)) for a,b in zip(A,B)]
    for i in range(n):
        p=next(j for j in range(i,n) if m[j][i])
        m[p],m[i]=m[i],m[p]
        d=m[i][i]
        m[i]=[x/d for x in m[i]]
        for j in range(n):
            if i!=j and m[j][i]:m[j]=[v-m[j][i]*u for v,u in zip(m[j],m[i])]
    return [a[n:] for a in m]
def occupations(m,b):
    return [tuple(l.count(x) for x in range(len(b))) for l in it.combinations_with_replacement(range(len(b)),m)]
def generator(d,c,m,eps=F(0),ind=False):
    states=occupations(m,d)
    q=[[F(0)]*len(states) for _ in states]
    inv=[1/F(h) if h else eps/2 for h in d]
    for i,s in enumerate(states):
        for j,h in enumerate(s):
            if not h:continue
            for k in (j-1,j+1):
                if not 0<=k<len(d):continue
                t=list(s);t[j]-=1;t[k]+=1
                y=states.index(tuple(t))
                a=c[min(j,k)]*h*inv[j]*(1 if ind else 1+s[k]*inv[k])
                q[i][y]+=a;q[i][i]-=a
    return states,q
def test(dim,edges,m,ind=False):
    st,Q=generator(dim,edges,m,ind=ind)
    st1,R=generator(dim,edges,m,F(1),ind=ind)
    sink=[i for i,x in enumerate(st) if x[0]+x[-1]==m]
    trans=[i for i in range(len(st)) if i not in sink]
    p=[[int(i==j) for j in sink] for i in range(len(st))]
    a=solve([[-Q[i][j] for j in trans] for i in trans],[[Q[i][j] for j in sink] for i in trans])
    for i,h in zip(trans,a):p[i]=h
    for i,row in enumerate(Q):
        assert sum(p[i])==1
        assert not any(sum(x*f[k] for x,f in zip(row,p)) for k in range(m+1))
    reduced=[[sum(R[i][j]*p[j][k] for j in range(len(st))) for k in range(m+1)] for i in sink]
    r=1/(2*sum(1/F(x) for x in edges))
    target=[[r*((m-i)*(k==i+1)+i*(k==i-1)-m*(k==i)) for k in range(m+1)] for i in range(m+1)]
    assert reduced==target, (reduced,target)
    hit=[p[i] for i,x in enumerate(st) if x[1]==m][0]
    return hit,r
if __name__=="__main__":
 for d,c in [([0,2,0],[1,1]),([0,2,2,0],[1]*3),([0,2,2,0],[1,2,3]),([0,2,2,2,0],[1]*4)]:
    for ind in (False,True):
        p,r=test(d,c,1,ind);q,_=test(d,c,2,ind)
        v=q[-1]-p[-1]**2
        print("dim",d,"c",c,"independent",ind,"p",str(p[-1]),"pair",list(map(str,q)),"var",str(v),"r",str(r))
        if ind or len(d)==3:assert v==0
        else:assert v>0
        if not ind and len(d)==4 and c==[1]*3:assert v==F(1,126)
