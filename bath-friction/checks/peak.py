#!/usr/bin/env python3
"""G6. Damped nonlinear dimer. Python 3.10+, no dependency to check.
--generate writes a NEW witness only; floats propose but never validate bounds.
All public bounds are rational inequalities. For a conductance g, 1/g is
strictly convex as a function of log gamma by the separate G6 proof.
"""
import sys, json, importlib.util, math
from pathlib import Path
from fractions import Fraction as F
base=Path(__file__).resolve().parent
assert __debug__
spec=importlib.util.spec_from_file_location("dimer",base/'conductance.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
out=base/'peak_bounds.json'
S=10**12
def interval(lo,hi):
 assert lo<=hi
 return [lo*S//1,-((-hi*S)//1)]
def isqrt_range(x,y):
 assert 0<x<=y
 n=10**15
 return F(math.isqrt(x*n*n//1),n),F(1+math.isqrt(y*n*n//1),n)
def static():
 z,Z=w.moment(0,w.R)
 l,h=w.moment(0,w.Fc);a,b=w.moment(0,w.Tc)
 l2,h2=w.moment(2,w.R)
 assert min(z,l,a,l2)>0
 m,M=1+F(l,2*Z),1+F(h,2*z)
 q,Q=(1+F(l2,Z))/2,(1+F(h2,z))/2
 v,V=F(9,8)+F(l,Z)+F(a,8*Z),F(9,8)+F(h,z)+F(b,8*z)
 k,K=m-F(1,2),M-F(1,2)
 u,U=1+m-1/q,1+M-1/Q
 assert 0<u<=U<=k and 0<m<=M
 A,B=isqrt_range(k,K);C,D=isqrt_range(u,U)
 alpha=V/m**2-1
 assert 0<alpha<1
 vals={'m':interval(m,M),'Q':interval(q,Q),'v':interval(v,V)}
 for tag,kk,lr in [('curvature',K,(A,B)),('variance',U,(C,D))]:
  beta=(1+M)*kk/m**2-1
  c=alpha+beta
  assert 0<=beta<1 and c<=F(1,2)
  lower=isqrt_range(1+c,1+c)[0]*2/(2+c)
  vals[tag]=dict(gamma=interval(*lr),analytical_guarantee_floor=lower*S//1)
 return vals,[(A,B),(C,D)]
def propose():
 import numpy as np
 tools=[w.gram(17,j) for j in (True,False)]
 # Widening or narrowing this search does not affect the checker.
 # Optimize the finite Gram matrix without trusting its conditioning.
 def matrix_at(fn):
  d=dict(zip(fn.__code__.co_freevars,(a.cell_contents for a in fn.__closure__)))
  mat,Z=d['A'],np.array(d['lin'])
  def obj(t):
   m=mat+t*t*d['B'];c=np.sqrt(np.diag(m))
   return t*float((Z/c) @ np.linalg.solve(m/c[:,None]/c,Z/c))
  return obj
 obj=matrix_at(tools[0])
 lo,hi=.55,1.4
 for _ in range(40):
  a=lo+(hi-lo)/3;b=hi-(hi-lo)/3
  if obj(a)>obj(b):hi=b
  else:lo=a
 t=F(round((hi+lo)/2*10**7),10**7)
 _,ints=static();gs=[t*F(100000,100001),t,t*F(100001,100000)]
 gs.extend([(x+y)/2 for x,y in ints])
 def make(g):return dict(g=str(g),lower=tools[0](g),upper=tools[1](g))
 return {'tests':[make(g)for g in gs]}
def verify(record):
 p=record['tests']
 info,ints=static()
 assert len(p)==5
 gs=[F(row['g']) for row in p]
 assert 0<gs[0]<gs[1]<gs[2] and gs[0]*gs[2]==gs[1]**2
 rs=[]
 for g,r in zip(gs,p):
  f=w.ratio(r['lower'],g,True);h=1-w.ratio(r['upper'],g,False)
  assert 0<f<=h<1
  rs.append((2/(g*h),2/(g*f)))
 assert rs[1][1]<min(rs[0][0],rs[2][0]),'peak bracket unproved'
 # Secants bounding the minimum resistance from below on either side of the midpoint.
 rl=2*rs[1][0]-max(rs[0][1],rs[2][1]);rh=rs[1][1]
 assert 0<rl<=rh
 item={'equilibrium':info,'peak_damping':interval(gs[0],gs[2]),
       'peak_conductance':interval(1/rh,1/rl)}
 for i,((a,b),tag)in enumerate(zip(ints,['curvature','variance']),3):
  # Restore the exact, possibly irrational damping via the friction comparison bound.
  g=gs[i];assert a<=g<=b
  eps=max(g/a,b/g)
  l,u=rs[i]
  item[tag+'_ratio']=interval(rl/(eps*u),min(F(1),rh*eps/l))
  assert item[tag+'_ratio'][0]>=info[tag]['analytical_guarantee_floor']>0
 return item
if __name__=='__main__':
 if '--generate' in sys.argv:
  rec=propose();rec['certified_times_1e12']=verify(rec)
  with out.open('x')as f:json.dump(rec,f,indent=1)
 else:rec=json.loads(out.read_text())
 val=verify(rec)
 assert val==rec['certified_times_1e12']
 print(json.dumps(val,sort_keys=True))
 if '--negative' in sys.argv:
  import copy
  for key in range(5):
   aa=copy.deepcopy(rec)
   aa['tests'][key]['lower'][0][-1]='1'
   try:y=verify(aa)
   except AssertionError:continue
   assert y!=val
  print('5 altered lower witnesses rejected')
