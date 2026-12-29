"""G5. Independent rational checker for the fixed nonlinear dimer.
Running without --solve never uses NumPy. All bounds are rational, assuming
the stated Poisson identity in the paper. The floating search has no proof authority.
T=1; pinning 1; interaction r^2/2+(1-cos r)/2. Rotation (x,y),(u,v).
P(x,u),Q(x,u) use unnormalised probabilists' Hermite polynomials in u.
The relative equilibrium x weight is N(0,1/3) times exp(cos(sqrt(2)x)/2).
"""
from fractions import Fraction as F
from pathlib import Path
from math import factorial as fac,comb,prod
from functools import lru_cache
from collections import defaultdict
import sys,json,copy
root=Path(__file__).resolve().parent
plan=json.loads((root/'parameters.json').read_text())
assert plan['T']==1 and plan['N']==2 and plan['delta']=='1/2' and plan['pinning']==1
K=42
SCALE=10**88
STORE=10**56
R,Fc,Fs,Tc,Ts=range(5)
# 1, cos(sqrt(2)x), sqrt(2)sin(sqrt(2)x), cos(2sqrt(2)x), sqrt(2)sin(2sqrt(2)x)
@lru_cache(None)
def expon(k):
 # exp(-k^2/3) enclosure using alternating sums and outward rounding
 x=F(k*k,3*4096);assert 0<=x<1
 term=F(1);s=term
 for i in range(1,61):
  term=term*(-x)/i;s+=term
 l=s-term*x/61;h=s
 a=l*SCALE//1;b=-((-h*SCALE)//1)
 for i in range(12):a,b=a*a//SCALE,-((-b*b)//SCALE)
 return F(a,SCALE),F(b,SCALE)
@lru_cache(None)
def herm_fact(k,n):
 # M_n(k) = a_n(k) exp(-k^2/3). cosine at even n, sqrt(2) sine at odd n.
 if n==0:return F(1)
 if n==1:return F(2*k,3)
 return (F(n-1)*herm_fact(k,n-2)+F((2 if n%2 else -1)*k)*herm_fact(k,n-1))/3
weights=defaultdict(F)
for j in range(K+1):
 for i in range(j+1):
  weights[j-2*i]+=F(comb(j,i),4**j*fac(j))
@lru_cache(None)
def moment(n,b):
 # interval of unnormalised equilibrium moments. Use Fourier symmetry.
 sine=(b in (Fs,Ts)); k=(0,1,1,2,2)[b]
 if n%2!=int(sine):return 0,0
 l=h=F(0)
 for u,wt in weights.items():
  v=wt*herm_fact(k+u,n)
  lo,hi=expon(k+u)
  l+=min(v*lo,v*hi);h+=max(v*lo,v*hi)
 rem=F(4,2**(K+1)*fac(K+1))*(1+herm_fact(0,2*n))
 # e^(1/2)<2 and |basis|<=2; |x|^n<=1+x^(2n).
 return (l-rem)*STORE//1,-((-(h+rem)*STORE)//1)
def mul(i,j):
 if i>j:i,j=j,i
 if i==R:return ((j,F(1)),)
 if i==Fc and j==Fc:return ((R,F(1,2)),(Tc,F(1,2)))
 if i==Fs and j==Fs:return ((R,F(1)),(Tc,F(-1)))
 if i==Fc and j==Fs:return ((Ts,F(1,2)),)
 raise ValueError()
def magnitude(z):return sum(abs(v) for v in z.values())
def poly(pairs):
 y=defaultdict(F)
 for k,w in pairs:
  if k[0]>=0 and k[1]>=0:y[k]+=w
 return {k:v for k,v in y.items() if v}
def add(*polys):
 return poly((k,v) for f in polys for k,v in f.items())
def mulc(p,c):return poly((k,v*c)for k,v in p.items())
def dx(p):
 z=[]
 for (j,n,b),v in p.items():
  if n:z.append(((j,n-1,b),n*v))
  if b==Fc:z.append(((j,n,Fs),-v))
  elif b==Fs:z.append(((j,n,Fc),2*v))
  else:assert b==R
 return poly(z)
def op(p):
 # (u d_x - (3x+S/2)d_u)P
 out=[]
 for (j,n,b),v in dx(p).items():out.extend([((j+1,n,b),v),((j-1,n,b),j*v)])
 for (j,n,b),v in p.items():
  if j:
   assert b==R
   out.extend([((j-1,n+1,R),-3*j*v),((j-1,n,Fs),-F(1,2)*j*v)])
 return poly(out)
def make(P,Q):
 assert all(j for (j,n,b) in Q)
 AP=op(P);Q=add(Q,{k:v for k,v in AP.items()if k[0]==0})
 g1=add(AP,mulc(Q,-1));g2=add(P,op(Q))
 assert all(j for (j,n,b) in g1)
 return P,Q,g1,g2
def basis(deg,lower):
 out=[]
 for b in (0,1):
  for j in range(int(b==1),deg+1):
   if j%2!=int(lower)^(b%2):continue
   for n in range(1-j%2,deg+1-j,2):
    p={(j,n,R):F(1)}
    out.append((b,j,n,make(p if not b else {},p if b else {})))
 return out
def pack(weights):
 P,Q={},{}
 for b,j,n,c in weights:
  assert b in (0,1) and 0<=j<=40 and 0<=n<=40 and (j>0 or b==0)
  z=(P,Q)[b]
  assert (j,n,R) not in z
  z[j,n,R]=F(c)
 return make(P,Q)
def norm_pol(p,tag):
 z=defaultdict(F);groups=defaultdict(list)
 for (j,n,b),v in p.items():groups[j].append((n,b,v))
 for j,items in groups.items():
  if tag==0:w=F(fac(j)*j)
  elif tag==1:w=F(fac(j)*(j+1))
  elif tag==2:assert j>0;w=F(fac(j),j)
  elif tag==3:w=F(fac(j),j+1)
  for index,(n,b,v)in enumerate(items):
   for off,(r,c,t)in enumerate(items[:index+1]):
    for d,a in mul(b,c):z[n+r,d]+=v*t*w*a*(2 if off!=index else 1)
 return z
def integral(z):
 l=h=F(0)
 for k,v in z.items():
  if not v:continue
  a,b=moment(*k);l+=v*(a if v>=0 else b);h+=v*(b if v>=0 else a)
 return l/STORE,h/STORE
def ratio(weights,gamma,lower):
 parts=pack(weights);p=parts[3 if lower else 1]
 t=F(1,2)if lower else gamma
 a,b=integral({(n,k):v*t for (j,n,k),v in p.items()if j==1})
 # numerator absolute lower bound, denominator upper bound
 u=max(a,-b,F(0))**2
 norm=F(0)
 for i,p in enumerate(parts):
  norm+=integral(norm_pol(p,i))[1]*(gamma**2 if i<2 else F(1))
 Z=F(moment(0,R)[1],STORE)
 assert norm>0 and Z>0
 return 2*u/(Z*norm)
def gram(deg,lower):
 import numpy as np
 bas=basis(deg,lower);d=len(bas)
 A=np.zeros((d,d));B=A.copy()
 def mean(n,b):
  l,h=moment(n,b)
  return float(F(l+h,2*STORE))
 def product(x,y,i):
  out=0.
  for (j,n,b),v in x.items():
   wt=fac(j)*[j,j+1,1/max(1,j),1/(j+1)][i]
   for (k,r,c),u in y.items():
    if j!=k:continue
    out+=float(v*u)*wt*sum(float(w)*mean(n+r,t)for t,w in mul(b,c))
  return out
 lin=[]
 for i,(_,_,_,p) in enumerate(bas):
  lin.append(sum(float(v)*mean(n,b) for(j,n,b),v in p[3 if lower else 1].items()if j==1))
  for j,(_,_,_,q) in enumerate(bas[:i+1]):
   A[i,j]=A[j,i]=sum(product(p[r],q[r],r)for r in [2,3])
   B[i,j]=B[j,i]=sum(product(p[r],q[r],r)for r in [0,1])
 def solve(gamma):
  mat=A+float(gamma)**2*B
  c=np.sqrt(np.diag(mat));T=mat/c[:,None]/c
  x=np.linalg.solve(T,np.array(lin)/c)/c
  return [[r,j,n,format(w,'.17g')]for w,(r,j,n,_)in zip(x,bas)if abs(w)>1e-28]
 return solve
def readings():
 v=json.loads((root/plan['source']).read_text())
 tr=next(r for r in v if r['m']==plan['m'] and r['ratio']==plan['extent'])
 return [F(k,10**12) for k in tr['points_times_1e12']],list(map(F,plan['heldout_t']))
def calc(t,z):
 assert t==F(z['point'])
 ga=t*F(plan['gamma0'])
 l=ratio(z['lower'],ga,True);h=1-ratio(z['upper'],ga,False)
 assert 0<l<=h<1
 return l,h
def dyad(t,lo,hi,n=10**13):
 return dict(t=str(t),G3_lo_1e13=lo*n//1,G3_hi_1e13=-((-hi*n)//1))
def forecast(inputs,observed,t):
 def b(t,arr):return prod((t-v)/(t+v) for v in arr)
 x=b(t,inputs);eta=2*x/(1+x*x)
 arr=[eta*2*v*v/((t*t-v*v)*b(v,inputs[:i]+inputs[i+1:]))for i,v in enumerate(inputs)]
 lo=hi=F()
 for w,(a,c)in zip(arr,observed):
  lo+=min(a*w,c*w);hi+=max(a*w,c*w)
 assert 0<lo<=hi and abs(eta)<1
 mid=(lo+hi)/2
 return lo/(1+abs(eta)),hi/(1-abs(eta)),mid,abs(eta)
def main():
 zfile=root/'witnesses.json'
 train,test=readings()
 solve='--solve' in sys.argv
 if solve:
  deg=int(sys.argv[sys.argv.index('--solve')+1])
  make_lo=gram(deg,True);make_hi=gram(deg,False)
 else:
  data=json.loads(zfile.read_text());deg=data['degree']
 def get(t):
  if solve:
   ga=t*F(plan['gamma0'])
   return dict(point=str(t),lower=make_lo(ga),upper=make_hi(ga))
  return data['witness'][str(t)]
 wit={str(t):get(t)for t in train}
 obs=[calc(t,wit[str(t)])for t in train]
 pred=[forecast(train,obs,t)for t in test]
 # Only evaluate the additional conductances after fixing all predictions.
 wit.update({str(t):get(t)for t in test})
 actual=[calc(t,wit[str(t)])for t in test]
 tab=[]
 for t,(l,h) in zip(train+test,obs+actual):
  tab.append(dyad(t,l,h))
  print('fit'if t in train else 'test','gamma',float(t)/5,round(float(l),11),round(float(h),11),'gap',float(h/l-1),flush=True)
 weights=[]
 for t,(lo,hi,mid,r),(l,h) in zip(test,pred,actual):
  assert max(lo,l)<=min(hi,h)
  e=max(abs(mid/l-1),abs(mid/h-1))
  weights.append(e)
  rec=dyad(t,lo,hi)
  rec.update(mid=float(mid),eta=float(r),worst_rel_1e12=-((-e*10**12)//1))
  print('predict',float(t),float(mid),float(e),flush=True)
  tab.append(rec)
 summary=dict(measurement_count=len(train),heldout_count=len(test),max_rel_error_1e12=-((-max(weights)*10**12)//1),
  largest_rel_width_1e12=-((-max(h/l-1 for l,h in obs+actual)*10**12)//1))
 print(summary)
 if solve:
  if '--write' in sys.argv:zfile.write_text(json.dumps(dict(degree=deg,witness=wit,table=tab,summary=summary),indent=1))
 else:
  assert data['summary']==summary and data['table']==tab
  if '--negative' in sys.argv:
   for key,v in wit.items():
    bad=copy.deepcopy(v)
    bad['lower'][0][3]=str(F(bad['lower'][0][3])+1)
    try:l,h=calc(F(key),bad)
    except AssertionError:continue
    assert dyad(F(key),l,h)!=dyad(F(key),*calc(F(key),v))
   print('all',len(wit),'mutated witnesses rejected')
if __name__=='__main__':main()
