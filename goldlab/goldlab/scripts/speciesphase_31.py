"""§456: метка = сорт: наблюдатель знает сорт события (метку), не знает толстой тени. Незнание по каждому сорту отдельно, сорта независимы: ν = Σ_y |S_y|²/N, k = π. Без усреднения — по наблюдателю."""
import sys, math, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from divergence_31 import crystal_sh
from goldlab.world.iterate import thin_labels
from scipy.special import j1
RHO=float(sys.argv[1]); TS=[float(x) for x in sys.argv[2].split(',')]; NOBS=int(sys.argv[3]); K=math.pi
Yw,Yp,r=thin_labels(RHO); y2=np.sort((Yp**2).sum(1)); L=len(y2); Ry=np.sqrt(np.clip(r*r-y2,0,None))
rho_=np.linspace(0,r,20001)[1:]; dr=rho_[1]-rho_[0]
def Aball(oq):
    a=np.sqrt((oq**2).sum()); z=2*K*rho_*a; ang=np.where(z>1e-9,2*j1(z)/np.maximum(z,1e-30),1.0)
    F=np.concatenate([[0],np.cumsum(rho_**3*np.exp(1j*K*(rho_**2+a*a))*ang)*dr]); idx=np.minimum((Ry/dr).astype(int),len(F)-1)
    return 4*F[idx]/np.maximum(Ry,1e-12)**4
rng=np.random.default_rng(7); ETA=0.8; print('ρ = %.2f, меток %d' % (RHO,L))
for o in range(NOBS):
    c=rng.uniform(-1e4,1e4,4); P,Q=crystal_sh([(c[k]-0.6,c[k]+0.6) for k in range(4)],r)
    if not len(P): continue
    i=np.argmin(((P-c)**2).sum(1)); po,oq=P[i],Q[i]; A=Aball(oq); line=[]
    for T in TS:
        dt,dx=T*math.cosh(ETA),T*math.sinh(ETA); hw=T/2*math.exp(ETA)+0.5
        P,Q=crystal_sh([(po[0]-dt-0.2,po[0]+0.2),(po[1]-dx-hw,po[1]+hw),(po[2]-T/2-0.5,po[2]+T/2+0.5),(po[3]-T/2-0.5,po[3]+T/2+0.5)],r)
        d=P-po; e=d+np.array([dt,dx,0,0])
        m=(d[:,0]<0)&(d[:,0]**2-(d[:,1:]**2).sum(1)>1e-12)&(e[:,0]>0)&(e[:,0]**2-(e[:,1:]**2).sum(1)>1e-12)
        Q=Q[m]; cnt=np.searchsorted(y2,r*r-(Q**2).sum(1),side='left'); z=np.exp(1j*K*((Q-oq)**2).sum(1))
        zs=np.bincount(cnt,weights=z.real,minlength=L+1)+1j*np.bincount(cnt,weights=z.imag,minlength=L+1); ns=np.bincount(cnt,minlength=L+1)
        Zj=np.cumsum(zs[::-1])[::-1][1:L+1]; Nj=np.cumsum(ns[::-1])[::-1][1:L+1]                  # метка j: места с cnt > j
        Sj=Zj-Nj*A; N=Nj.sum(); line.append('T=%g N=%.2g ν_сорт=%.3f' % (T,N,(abs(Sj)**2).sum()/N))
    print('наблюдатель %2d: ' % o + '; '.join(line), flush=True)
