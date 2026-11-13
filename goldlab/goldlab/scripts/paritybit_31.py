"""§455: скрытый бит события при k = π. Тождество s² − σ² = m — целое (`noise-shadow-doc`), поэтому e^{iπσ²} = e^{iπs²}·(−1)^m: скрытая часть фазы — один бит (−1)^m.
Для одного наблюдателя (без усреднения) — сумма битов Σ(−1)^m по вложенным ромбам T = 4 … 30 (в шагах ā). Запуск: python paritybit_31.py RHO номер_наблюдателя."""
import sys, os, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.jitter import crystal_sh
from goldlab.world.core import r_for_density
RHO=float(sys.argv[1]); r=r_for_density(RHO,4); A=RHO**-0.25; rng=np.random.default_rng(int(sys.argv[2])); ETA=0.8
c=rng.uniform(-1e4,1e4,4); P,Q=crystal_sh([(c[k]-1,c[k]+1) for k in range(4)],r); i=np.argmin(((P-c)**2).sum(1)); po,oq=P[i],Q[i]
Tmax=30*A; dt,dx=Tmax*math.cosh(ETA),Tmax*math.sinh(ETA); hw=Tmax/2*math.exp(ETA)+0.5
P,Q=crystal_sh([(po[0]-dt-0.2,po[0]+0.2),(po[1]-dx-hw,po[1]+hw),(po[2]-Tmax/2-0.5,po[2]+Tmax/2+0.5),(po[3]-Tmax/2-0.5,po[3]+Tmax/2+0.5)],r)
d=P-po; s2=d[:,0]**2-(d[:,1:]**2).sum(1); sig2=((Q-oq)**2).sum(1); m=s2-sig2
mi=np.round(m); print('ρ=%g наблюдатель %s: |m − целое| max %.1e' % (RHO,sys.argv[2],np.abs(m-mi)[(d[:,0]<0)&(s2>0)].max()))
coin=1-2*(mi.astype(np.int64)%2)
for T in [x*A for x in (4,6,8,12,16,20,25,30)]:
    dtt,dxx=T*math.cosh(ETA),T*math.sinh(ETA); e=d+np.array([dtt,dxx,0,0])
    msk=(d[:,0]<0)&(s2>1e-12)&(e[:,0]>0)&(e[:,0]**2-(e[:,1:]**2).sum(1)>1e-12)
    N=msk.sum(); S=coin[msk].sum()
    print('  T=%5.1f N=%7d  Σ(−1)^m = %6d  S²/N = %.3f' % (T/A,N,S,S*S/N))
