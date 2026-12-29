#!/usr/bin/env python3
"""Independent implementation of a *numerical* cross-check (not the proof).
It never imports the rational/Fourier code. Integrate directly on x,u and
recover the constrained vector field by quadrature in u. Python + NumPy.
"""
import math,json,sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite_e import hermegauss,hermevander
from numpy.polynomial.legendre import leggauss
root=Path(__file__).resolve().parent
read=lambda n:json.loads((root/n).read_text())
def check(n):
 # Composite quadrature on the x line; Gaussian integral on u.
 a,b=leggauss(n)
 x=((np.arange(-12,12)[:,None]+.5)+a[None,:]/2).ravel()
 w=np.tile(b/2,24)*np.exp(-1.5*x*x+.5*np.cos(np.sqrt(2)*x));w/=np.sum(w)
 m=float(w@(1+.5*np.cos(np.sqrt(2)*x)));q=.5*(1+w@(x*x))
 ga=[math.sqrt(m-.5),math.sqrt(1+m-1/q)]
 U=3*x+math.sqrt(.5)*np.sin(np.sqrt(2)*x)
 dU=3+np.cos(np.sqrt(2)*x)
 u,ww=hermegauss(32)
 ww/=ww.sum()
 # Orthonormalized Hermite evaluation only. Coordinates of A_x f will
 # be reconstructed by independent integration instead of coefficient algebra.
 J=np.arange(24)
 fac=np.array([float(math.factorial(int(t)))for t in J])
 H=hermevander(u,23)
 h=H/np.sqrt(fac)
 dH=np.roll(H,1,axis=1)*J
 dh=dH/np.sqrt(fac)
 ddh=np.roll(H,2,axis=1)*J*(J-1)/np.sqrt(fac)
 def av(y):return float(w@(y@ww))
 def test(trial,g,L,bad=False):
  fx=np.zeros((2,3,len(x),len(J)))
  for t,j,r,v in trial:
   for l in range(min(2,r)+1):
    fx[t,l,:,j]+=float(F(v))*math.prod(range(r-l+1,r+1))*x**(r-l)
  if not bad:
   fx[1,0,:,0]=fx[0,1,:,1]-U*fx[0,0,:,1]
   fx[1,1,:,0]=fx[0,2,:,1]-U*fx[0,1,:,1]-dU*fx[0,0,:,1]
  P,Q=fx[:,0]@H.T;dp,dq=fx[:,0]@dH.T
  xp,xq=fx[:,1]@H.T
  aa=u*xp-U[:,None]*dp-Q;bb=u*xq-U[:,None]*dq+P
  A0=(aa*ww)@h;A1=(bb*ww)@h
  if bad:return float(w@(A0[:,0]**2))
  A0[:,0]=0.;A0/=np.maximum(J,1)
  A1/=J+1
  v0=A0@dh.T;v1=A1@dh.T;v2=A1@h.T
  r0=u*v0-A0@ddh.T-aa
  r1=u*v1-A1@ddh.T+v2-bb
  residue=math.sqrt(av(r0*r0+r1*r1))
  assert residue<2e-10
  zsq=av(v0*v0+v1*v1+v2*v2)
  dsq=av(dp*dp+dq*dq+Q*Q)
  # Raw dot products of (v,u)/2 against Z or Df after integrating y,v.
  proj=.5*av(v1+u*v2) if L else .5*g*av(dq+u*Q)
  return 2*proj**2/(zsq+g*g*dsq),residue
 a5=read('witnesses.json');a6=read('peak_bounds.json')
 cert=a6['certified_times_1e12']
 allrows=[]
 for t in a5['table'][:12]:
  r=a5['witness'][t['t']]
  allrows.append((float(F(t['t'])/5),r,(t['G3_lo_1e13']*1e-13,t['G3_hi_1e13']*1e-13)))
 for r in a6['tests']:
  allrows.append((float(F(r['g'])),r,None))
 err,defect,width,broken=[],[],[],[]
 rec=[]
 for g,row,ref in allrows:
  l,v=test(row['lower'],g,True);b,vv=test(row['upper'],g,False)
  a=1-b
  defect.extend([v,vv])
  if ref:err.append(max(abs(l-ref[0]),abs(a-ref[1])))
  assert -3e-14<a-l<3e-12
  width.append((a-l)/l)
  broken.append(test(row['lower'],g,True,bad=True))
  rec.append(g*(a+l)/4)
 def errbound(x,p):
  return max(0,p[0]*1e-12-x,x-p[1]*1e-12)
 for i,name in enumerate(['curvature','variance']):
  assert errbound(ga[i],cert['equilibrium'][name]['gamma'])<3e-13
  assert errbound(rec[-2+i]/rec[-4],cert[name+'_ratio'])<2e-11
 assert rec[-4]>max(rec[-5],rec[-3])
 assert max(err)<3e-13 and min(broken)>1e-8
 return dict(nodes_x=len(x),nodes_u=len(u),curvature=m,variance=float(q),
  gamma_static=ga,central_conductance=rec[-4],average_square_defect_without_Q0_min=min(broken),
  max_residual_norm=max(defect),max_error_vs_outward_endpoints=max(err),
  max_relative_width=max(width),g=rec)
if __name__=='__main__':
 a=check(14);b=check(22)
 diff=max(abs(x-y)for x,y in zip(a.pop('g'),b.pop('g')))
 assert diff<1e-13
 result=dict(sets=17,witnesses=34,changed_checks=17,coarse=a,fine=b,max_change=diff)
 print(json.dumps(result))
 if '--write' in sys.argv:
  with (root/'quadrature.json').open('x')as f:json.dump(result,f,indent=1)
