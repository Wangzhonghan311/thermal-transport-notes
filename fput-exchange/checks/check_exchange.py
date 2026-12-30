"""Finite algebra and scale checks for the exchange manuscript. Run with Python 3."""
from fractions import Fraction as Q
from itertools import combinations, product
from math import factorial, sqrt, pi, exp, log, cos, sin, fsum
from random import Random

def two_inverse_tests():
    rng=Random(850)
    def rv():
        return Q(rng.randrange(-10,11),rng.randrange(1,9))
    T=Q(3,5)
    def test():
        p={i:rv() for i in range(-11,14)}
        f={i:rv() for i in range(-11,14)}
        V={i:rv() for i in f}
        Fp={i:rv() for i in f}
        K={i:z*z-T for i,z in p.items()}
        dp=lambda i:f[i]-f[i-1]
        dV=lambda i:f[i]*(p[i+1]-p[i])
        dF=lambda i:Fp[i]*(p[i+1]-p[i])
        dK=lambda i:2*p[i]*dp(i)
        h,a,B,C,v,mu=rv(),rv(),rv(),rv(),rv(),rv()
        aa=(f[0]*a-h)/T
        bb=(f[0]*B-a)/T
        cc=(f[0]*C-(aa-mu*f[0]))/T
        vv=(f[5]*v-V[5])/T
        rdot=p[1]-p[0]
        q=lambda i:K[i+1]-p[i]*p[i+1]
        qrev=K[0]-p[0]*p[1]
        assert h==-(aa*rdot*p[1]+a*dp(1))+a*f[1]+aa*q(0)
        assert a*f[1]==((bb*rdot*p[0]+B*dp(0))*f[1]+B*p[0]*dF(1)
                      +B*f[-1]*f[1]+bb*qrev*f[1]-B*p[0]*dF(1))
        assert aa*K[5]==(-(cc*rdot*p[1]+C*dp(1))*K[5]-C*p[1]*dK(5)
                          +mu*f[0]*K[5]+C*f[1]*K[5]+cc*q(0)*K[5]+C*p[1]*dK(5))
        assert f[0]*V[5]==(-f[0]*(vv*(p[6]-p[5])*p[6]+v*dp(6))-dF(0)*v*p[6]
                          +dF(0)*v*p[6]+f[0]*v*f[6]+f[0]*vv*q(5))
        # Recombine the local identities without discarding differences or cross terms.
        beta, delta = rv(), abs(rv())
        eta=(beta+mu)/(Q(1,2)+delta)
        energy=V[5]+K[5]/2
        six=(B*f[-1]*f[1]+(bb-beta)*K[0]*f[1]+C*f[1]*K[5]+cc*K[1]*K[5]
             -eta*(v*f[0]*f[6]+(vv-delta)*f[0]*K[6]))
        deriv=(-(aa*rdot*p[1]+a*dp(1))
               +(bb*rdot*p[0]+B*dp(0))*f[1]+B*p[0]*dF(1)
               -(cc*rdot*p[1]+C*dp(1))*K[5]-C*p[1]*dK(5)
               +beta*(dp(1)*K[5]+p[1]*dK(5))
               +eta*(dF(0)*v*p[6]+f[0]*(vv*(p[6]-p[5])*p[6]+v*dp(6))))
        differences=(aa*(K[1]-K[5])+beta*f[1]*(K[0]-K[5])-eta*delta*f[0]*(K[6]-K[5]))
        pairs=(-aa*p[0]*p[1]-bb*p[0]*p[1]*f[1]-B*p[0]*dF(1)
               -cc*p[0]*p[1]*K[5]+C*p[1]*dK(5)-beta*p[1]*dK(5)
               -eta*(dF(0)*v*p[6]-f[0]*vv*p[5]*p[6]))
        assert h==eta*f[0]*energy+six+deriv+differences+pairs
        for m in (1,2,3,4,7,10):
            for sign in (1,-1):
                pp=[p[i] if sign==1 else -p[1-i] for i in range(m+1)]
                kk=[z*z-T for z in pp]
                P=sum(Q(m+1-l,m)*pp[l] for l in range(1,m+1))
                left=(p[1]-p[0])*P-T
                right=sum(kk[l]-pp[0]*pp[l] for l in range(1,m+1))/m
                right+=(pp[1]-pp[0])*(P-pp[1])
                right+=sum(Q(m-l,m)*(pp[l]**2-pp[l+1]**2-pp[0]*(pp[l]-pp[l+1])) for l in range(1,m))
                assert left==right
    for _ in range(30):test()
    print("Eqs. 4, 5 and 14: 120 local identities, 30 recombinations and 360 outward transfers, rational")

def wave_arrays(L,n):
    # Smooth compact odd d with an arbitrary integer normalization.
    from functools import lru_cache
    def d(j):
        return (1 if j>0 else -1)*((abs(j)-L)*(2*L-abs(j)))**4 if L<abs(j)<2*L else 0
    @lru_cache(None)
    def H(j):
        return sum(d(u) for u in range(j-1,-2*L-1,-2))
    def Omega(i,j):
        if i*j>=0:return 0
        return (1 if i>0 else -1)*(H(i-j)-H(i+j))
    def W(i,j):return Omega(i,j)-Omega(i-1,j)
    def X(i,j):return W(i,j)-W(i+1,j)
    def cutoff(i):
        # Unnormalized C2 quintic, cutoff=1 throughout the source after rescaling.
        r=min(n,max(0,abs(i)-n))
        return n**5-10*n**2*r**3+15*n*r**4-6*r**5
    def z(i,j):return cutoff(i)*cutoff(j)
    def w(i,j):return z(i,j)*W(i,j)
    def x(i,j):return z(i,j)*(X(i,j)-int(i==0)*d(j))
    return d,H,Omega,W,X,z,w,x

def discrete_wave():
    from itertools import product
    rng=Random(4215)
    checked=0
    for L,n in ((4,11),(8,25),(13,45),(20,71)):
        d,H,Omega,W,X,Z,w,x=wave_arrays(L,n)
        def literal(i,j):
            return sum(d(i+j-1-2*l)*(int(i-l<=0)-int(j-l<=0)) for l in range(max(0,i,j)+1))
        for i,j in product(range(-2*n-2,2*n+3),repeat=2):
            if L<=8 or rng.randrange(30)==0:assert literal(i,j)==Omega(i,j)
            assert H(i)==H(-i)
            assert W(i,j-1)-W(i,j)+W(j,i-1)-W(j,i)==0
            assert X(i,j)+X(j,i)==int(i==0)*d(j)+int(j==0)*d(i)
            assert x(i,j)==-x(j,i)
            if i==0:assert X(i,j)==d(j)
            if j==0:assert X(i,j)==0
            if W(i,j):
                assert abs(i+j)<=2*L+6 and abs(i-j)>=L-4
                assert i>0>j or i<=0<j
            checked+=1
    # Deliberately flip the sign in the transverse factor. The identity should fail.
    assert any(X(i,j)-X(j,i)!=int(i==0)*d(j)+int(j==0)*d(i)
               for i in range(30) for j in range(-40,41))
    print("Eqs. 8-9: integer lattice pairs, including axes",checked)

def energy_flux_translation():
    # Sum an exact finite ring before and after the shift used in Eq. 12.
    # The cutoff is carried separately, so the remainder is evaluated directly.
    rng=Random(662)
    for L,n in ((4,11),(7,18)):
        N=6*n+10
        d,H,Om,W,X,Z,w,x=wave_arrays(L,n)
        a=[rng.randint(-3,3) for t in range(N)]
        v=[rng.randint(-3,3) for t in range(N)]
        r=lambda i:a[i%N]
        p=lambda i:v[i%N]
        F=lambda i:r(i)+r(i)**3
        h=lambda i:F(i)-3*r(i)
        V=lambda i:2*r(i)**2+r(i)**4
        E=lambda i:2*p(i)**2+V(i)-7   # 4 times a centered local energy
        J=lambda i:-4*p(i+1)*F(i)
        slots=range(-2*n-1,2*n+2)
        written=[(i,j,w(i,j)) for i,j in product(slots,repeat=2) if w(i,j)]
        layers=[]
        for i,j in product(slots,repeat=2):
            a1=(Z(i,j)-Z(i+1,j))*W(i+1,j)
            a2=(Z(i,j-1)-Z(i,j))*W(i,j-1)
            a3=w(i-1,j-1)-w(i,j)
            a4=x(i,j)
            if a1 or a2 or a3 or a4:layers.append((i,j,a1,a2,a3,a4))
        left=right=corr=0
        for l in range(N):
            for i,j,b in written:
                left+=b*(E(l+5)*((F(l+i)-F(l+i-1))*r(l+j)+p(l+i)*(p(l+j+1)-p(l+j)))
                         +(J(l+4)-J(l+5))*p(l+i)*r(l+j))
            right+=Z(0,0)*F(l)*E(l+5)*sum(d(j)*r(l+j) for j in slots)
            for i,j,b,c,e,g in layers:
                right+=g*E(l+5)*h(l+i)*r(l+j)
                right+=e*J(l+5)*p(l+i)*r(l+j)
                corr+=E(l+5)*(b*F(l+i)*r(l+j)+c*p(l+i)*p(l+j))
        assert left==right+corr and corr!=0
        print('Eq. 12: exact total derivative and nonzero cutoff error on ring',N)

def scale_power_check():
    M,L,N=Q(1,2),Q(7,12),Q(5,6)
    raw=[1-L,L,3*L-1,2*M+L-1,1-N+L,N+L-1,3*L-N-Q(1,2),3*L-N-M,
         3*L-N-1+M,5*L-N-M-Q(1,2),3*L-M-Q(1,2)]
    assert [x*12 for x in raw]==[5,7,9,7,9,5,5,5,5,13,9]
    a=Q(18,17)
    assert a*N<1 and a*min(raw)==Q(3,2)-a
    assert 1-a*(1-min(raw))==Q(13,34)
    print('Eq. 16: exponents in twelfths',*(int(x*12) for x in raw))

if __name__=="__main__":
    two_inverse_tests()
    discrete_wave()
    energy_flux_translation()
    scale_power_check()


def coefficient_scan():
    # Spatial coefficient norms alone, no Hamilton time evolution.
    rows=[]
    for L,n in [(8,40),(16,96),(32,214),(48,380)]:
        d,H,Omega,W,X,Z,w,x=wave_arrays(L,n)
        den=(sum(abs(d(i)) for i in range(-2*L,2*L+1))//2)*n**10
        v=[0]*7
        for i in range(-2*n-2,2*n+3):
            for j in range(-i-2*L-5,-i+2*L+6):
                p=w(i,j)
                q=x(i,j)
                shift=w(i-1,j-1)-p
                diff=p-w(i+1,j)
                r=(x(i-1,j-1)*int(min(abs(i-1),abs(j-1))>12)-
                   q*int(min(abs(i),abs(j))>12))
                v[0]+=p*p
                v[1]+=q*q
                v[2]+=shift**2*int(i!=1)
                v[3]+=diff**2
                v[4]+=r*r
                v[5]+=q*q*int(min(abs(i),abs(j))<=12)
                v[6]+=((Z(i,j)-Z(i+1,j))*W(i+1,j))**2+((Z(i,j-1)-Z(i,j))*W(i,j-1))**2
        scales=[n/L,n/L**3,n/L**3,1/L+n/L**3,n/L**5+1/L**3,1/L**3,1/(n*L)]
        ratios=[a/den**2/b for a,b in zip(v,scales)]
        assert all(0<=u<1e6 for u in ratios)
        rows.append(ratios)
        print('Eqs. 10-12: L,n and normalized finite squared norms',L,n,*(round(y,5) for y in ratios))
    assert rows[-1][0]>0 and rows[-1][-1]>0


if __name__=="__main__":
    coefficient_scan()
