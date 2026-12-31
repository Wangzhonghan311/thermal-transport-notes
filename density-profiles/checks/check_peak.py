"""Independent finite configuration tests of CF/PK. Standard library, exact except plots of ratios."""
from collections import defaultdict, deque, Counter
from fractions import Fraction as F
from itertools import product
from math import prod, lcm
from exact_graph import quadratic, solve

def cells(u,m):
    return tuple(int(sum(u[4*i+1:4*i+4])>=2) for i in range(m))

def swap(u,i):
    return u[:i]+(u[i+1],u[i])+u[i+2:]

def rate(u,e,m,lo,w):
    signs=cells(u,m)
    if e==4*m:
        return lo[signs[-1]]
    k,a=divmod(e,4)
    h,i,j=u[4*k+1:4*k+4]
    ok=(a in (1,2) or (a==0 and i==j) or
        (a==3 and h==i and (k+1==m or h==signs[k+1])))
    return F(2) if ok else F(1,w)

def pick(u,m):
    sig=cells(u,m)
    for i in range(m-1):
        if sig[i]!=sig[i+1]:
            return 4*i+3
    return 4*m

def weight(u,p):
    return p**sum(u)*(1-p)**(len(u)-sum(u))

def params(p,m,c,e,w):
    lo=(1/(e*(1-c)**m),1/(e*c**m))
    x=p*p*(3-2*p)
    B=1/(lo[0]*(1-x)**m+lo[1]*x**m)
    return lo,B

# Shortest paths in the original five-site dynamics; no formula for the flow is used.
def routing():
    d=Counter()
    for triple in product(range(2),repeat=3):
        u=(1,)+triple+(0,)
        goal=(0,)+triple+(1,)
        seen={u:[]}
        todo=deque([u])
        while todo:
            s=todo.popleft()
            for i in range(4):
                v=swap(s,i)
                if v not in seen and rate(s,i,1,(F(1),F(1)),100)==2:
                    seen[v]=seen[s]+[(s,i)]
                    todo.append(v)
        for s,i in seen[goal]:
            d[i,s[:i]+s[i+2:]]+=s[i]-s[i+1]
    return d
rout=routing()

def mark(m,p,c,e,w):
    lo,B=params(p,m,c,e,w)
    assert min(lo)>=F(1,w) and max(lo)<=2
    n=4*m+2
    chi=p*(1-p)
    charge=cost=last=F()
    jump=forbid=0
    for u in product(range(2),repeat=n):
        T=cells(u,m)
        G=lo[T[0]]*B if len(set(T))==1 else F()
        cut=pick(u,m)
        f=sum(z-p for z in u[1:cut+1])
        mu=weight(u,p)/chi
        div=0
        for i in range(n-1):
            if u[i]==u[i+1]:
                continue
            v=swap(u,i)
            r=rate(u,i,m,lo,w)
            assert r==rate(v,i,m,lo,w)
            jump+=1
            if r>F(1,w):
                assert cells(v,m)==T
                if i==cut and cut!=4*m:
                    raise AssertionError("blocked cut traversed")
            elif cut==i:
                forbid+=1
            y=u[i-i%4:i-i%4+5]
            q=G if i==4*m else G*rout[i%4,y[:i%4]+y[i%4+2:]]
            assert not q or i==4*m or r==2
            div+=q*(u[i+1]-u[i])
            if u[i]==1:
                g=sum(z-p for z in v[1:pick(v,m)+1])
                loss=int(i==0)-(g-f)
                assert not (i!=4*m and r>F(1,w)) or loss==0
                charge+=mu*r*loss**2
                cost+=mu*q*q/r
                if i==4*m:last+=mu*q*q/r
        assert div==G*(u[-1]-u[0])
    assert last==B and charge>=1/B and charge*cost>=1
    return B,1/charge,cost,2**n,jump,forbid

def exact(m,p,c,e,w):
    # R- by internal potentials, reservoirs are independently averaged.
    lo,B=params(p,m,c,e,w)
    s=4*m
    allint=list(product(range(2),repeat=s))
    ids={z:i for i,z in enumerate(allint)}
    ed=[]
    for u in product(range(2),repeat=s+2):
        for i in range(s+1):
            if u[i:i+2]!=(1,0):continue
            v=swap(u,i)
            ed.append((ids[u[1:-1]],ids[v[1:-1]],F(i==0),
                       rate(u,i,m,lo,w)*weight(u,p)/(p*(1-p))))
    G,_=quadratic(2**s,ed)
    # R+ by exact Poisson equations in individual particle-number sectors.
    cost=F()
    for k in range(1,s+2):
        states=[u for u in product(range(2),repeat=s+2) if sum(u)==k]
        ids={u:i for i,u in enumerate(states)}
        z=len(states)-1
        mat=[[F()]*z for _ in range(z)]
        rhs=[u[-1]-u[0] for u in states]
        for i,u in enumerate(states[:-1]):
            for j in range(s+1):
                if u[j]==u[j+1]: continue
                v=swap(u,j)
                r=rate(u,j,m,lo,w)
                mat[i][i]+=r
                if ids[v]!=z:mat[i][ids[v]]-=r
        ans=solve(mat,rhs[:-1])+[F()]
        for i,u in enumerate(states):
            assert sum(rate(u,j,m,lo,w)*(ans[i]-ans[ids[swap(u,j)]])
                       for j in range(s+1) if u[j]!=u[j+1])==rhs[i]
        cost+=weight(states[0],p)*sum(x*y for x,y in zip(rhs,ans))/(p*(1-p))
    assert cost>=1/G
    return 1/G,cost

# PK6 test in unnormalized centered coordinates y_i = den*p_i - num.
# The multiplication identities below are coefficient operations in subsets, no p=1/2 shortcut.
def repair(m,p,c,e,w,L):
    lo,B=params(p,m,c,e,w)
    a,b=p.numerator,p.denominator
    variance=a*(b-a)
    P,Q=0,4*m+1
    sites=tuple(4*i+k for i in range(m) for k in (1,2,3))
    def label(seq):
        u=[0]*(Q+1)
        for i,t in zip(sites,seq):u[i]=t
        T=cells(tuple(u),m)
        return B*lo[T[0]] if len(set(T))==1 else F()
    coeff={():F(1)}
    table={(u,()):label(u) for u in product(range(2),repeat=len(sites))}
    for i in sites:
        new={}
        for (u,A),x in table.items():
            if u[0]: continue
            y=table[(1,)+u[1:],A]
            new[u[1:],A]=(1-p)*x+p*y
            new[u[1:],A+(i,)]=(y-x)/b
        table=new
    coeff={A:x for (_,A),x in table.items() if x}
    assert coeff.pop(())==1
    assert all(1+sum(x*prod(b*u[k]-a for k,i in enumerate(sites) if i in A)
                     for A,x in coeff.items())==label(u)
               for u in product(range(2),repeat=len(sites)))
    flow=defaultdict(F)
    def route(i,j,U,t):
        cur=set(U)|{i}
        for k in list(range(i,j))+list(reversed(range(i,j-1))):
            if (k in cur)==(k+1 in cur):continue
            flow[k,tuple(sorted(cur-{k,k+1}))]+=t if k in cur else -t
            cur^={k,k+1}
        assert cur==set(U)|{j}
    for k in range(1,L+1):
        l,r=P-k,Q+k
        for A,x in coeff.items():
            for i in list(range(l,P))+list(range(Q,r)):
                flow[i,A]+=x/L
            route(A[0],r,A[1:]+(l,),-x/L)
            route(l,A[0],A[1:]+(r,),-x/L)
    residual=defaultdict(F)
    for A,x in coeff.items():
        residual[A+(Q,)]+=x
        residual[(P,)+A]-=x
    inside=F()
    for (i,A),x in flow.items():
        if not x:continue
        assert i not in A and i+1 not in A and len(A)>0
        residual[tuple(sorted(A+(i+1,)))]+=x
        residual[tuple(sorted(A+(i,)))]-=x
        if P<=i<Q:
            assert any(z<P or z>Q for z in A)
            inside+=x*x*variance**len(A)
    assert not any(residual.values())
    return inside,len(flow),len(residual)

if __name__=="__main__":
    total=Counter()
    for m in (1,2,3):
        for p,c in [(F(1,3),F(2,5)),(F(1,2),F(1,2)),(F(2,3),F(3,4))]:
            e=2**14
            w=e*2**12
            B,L,U,n,j,f=mark(m,p,c,e,w)
            total.update(states=n,oriented_swaps=j,blocked=f)
            print("m",m,"p",str(p),"center",str(c),"trial bounds / B",float(L/B),float(U/B))
            if m==1 or (m==2 and p==F(1,2)):
                R,S=exact(m,p,c,e,w)
                assert L<=R<=U and R<=S
                print(" full Poisson solves R-/B, R+/B",float(R/B),float(S/B))
                if m==2:print(" exact R- R+",R,S)
            packs=[repair(m,p,c,e,w,l) for l in (1,2,4,8)]
            for l,(t,b,h) in zip((1,2,4,8),packs):
                total.update(patch_edges=b,patch_rows=h)
                assert t*l<=2*packs[0][0]  # two sides via Cauchy
            print(" L * patch correction norm^2",*[round(float(l*s[0]),10)
                                          for l,s in zip((1,2,4,8),packs)])
    print("all exact identities passed",total)
