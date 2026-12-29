"""Search with floats, accept only a rational certificate.
Python standard library, no BLAS, no network. Friction ratio in [1,L].
"""
import json,math,sys
from fractions import Fraction as F
from pathlib import Path

def lin(A,b):
 a=[list(r)+[y] for r,y in zip(A,b)]
 n=len(a)
 for j in range(n):
  k=max(range(j,n),key=lambda i:abs(a[i][j]))
  a[j],a[k]=a[k],a[j]
  p=a[j][j];a[j]=[c/p for c in a[j]]
  for i in range(n):
   if i!=j:
    d=a[i][j];a[i]=[z-d*zz for z,zz in zip(a[i],a[j])]
 return [r[-1] for r in a]
def design(m,L):
 U=math.log(L)
 us=[U*(i+.5)/m for i in range(m)]
 def peaks(us):
  locations=[0]
  for i in range(1,m):
   l,r=us[i-1],us[i]
   for _ in range(43):
    q=(l+r)/2
    if sum(1/math.sinh(q-u) for u in us)>0:l=q
    else:r=q
   locations.append((l+r)/2)
  locations.append(U)
  logv=[sum(math.log(abs(math.tanh((q-u)/2)))for u in us) for q in locations]
  g=[[-1/math.sinh(q-u) for u in us]for q in locations]
  return [v-logv[-1]for v in logv[:-1]],[[j-k for j,k in zip(r,g[-1])] for r in g[:-1]]
 for k in range(40):
  g,H=peaks(us)
  if max(map(abs,g))<1e-11:break
  delta=lin(H,g);a=1
  while a>1e-8:
   c=[u-a*e for u,e in zip(us,delta)]
   if min(c)>0 and max(c)<U and sorted(c)==c and max(map(abs,peaks(c)[0]))<max(map(abs,g)):
    us=c;break
   a/=2
  else:raise ValueError()
 return [round(math.exp(u)*10**12) for u in us]
def b(x,ts):
 return math.prod((x-y)/(x+y) for y in ts)
def rel(x):return 2*x/(1+x*x)
def cert(inputs,L):
 ts=[F(i,10**12)for i in inputs];n=len(ts)
 assert F(1)<min(ts) and max(ts)<L and ts==sorted(set(ts))
 vals=[]
 for i in range(n+1):
  if not i:l=r=F(1)
  elif i==n:l=r=F(L)
  else:
   l,r=ts[i-1],ts[i]
   for _ in range(56):
    t=(l+r)/2
    if sum(s/(t*t-s*s)for s in ts)>0:l=t
    else:r=t
  val=b(l,ts)
  upper=math.prod(max(abs((l-a)/(l+a)),abs((r-a)/(r+a)))for a in ts)
  assert val*(-1)**(n-i)>0 and abs(val)<=upper
  vals.append((abs(val),upper))
 lo=rel(min(x[0]for x in vals));hi=rel(max(x[1] for x in vals))
 assert 0<lo<=hi<1 and hi-lo<F(1,10**10)
 # Check the residue formula on rational targets and spectra.
 for t in (F(1),F(L+1,2),F(L)):
  if t in ts:continue
  eta=rel(b(t,ts))
  def coeff(i):
   a=ts[i];d=b(a,ts[:i]+ts[i+1:])
   return eta*2*a*a/((t*t-a*a)*d)
  a=[coeff(i) for i in range(n)]
  for x in (F(0),F(1,19),F(1,2),F(1),F(17),F(10**4)):
   j=sum(z/(1+x*y*y)for z,y in zip(a,ts))
   assert abs(j*(1+x*t*t)-1)<=abs(eta)
   if x==0:assert j==1-eta
 scale=10**12
 return dict(ratio=L,m=n,points_times_1e12=inputs,rel_min_times_1e12=(lo*scale).__floor__(),rel_max_times_1e12=(hi*scale).__ceil__())
def main():
 p=Path(__file__).with_suffix('.json')
 new='--solve' in sys.argv
 rows=[cert(design(m,L),L) for L in (10,100) for m in (1,2,3,4,5,6,8,10)] if new else json.loads(p.read_text())
 for r in rows:
  assert cert(r['points_times_1e12'],r['ratio'])==r
  print(r['ratio'],r['m'],r['rel_min_times_1e12']/1e12,r['rel_max_times_1e12']/1e12,
        *([[round(x/1e12,6) for x in r['points_times_1e12']]] if r['m'] in (3,5) else []))
 if '--negative' in sys.argv:
  for r in rows:
   a=r['points_times_1e12'][:];a[0]=(a[0]+10**12)//2
   try:cert(a,r['ratio'])
   except AssertionError:continue
   raise RuntimeError('corruption accepted')
  print('all perturbed designs rejected')
 if new:p.write_text(json.dumps(rows,indent=1))
if __name__=='__main__':main()
