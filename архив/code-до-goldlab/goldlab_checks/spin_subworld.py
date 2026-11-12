"""Ф7, разбор-2: спин на под-мире (срез по часам ядра из большого мира) против прямого мира, одинаковые допуски (3e-5)."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
W,obs=Ru.observed_world(M,0.6,7.5,rho=1.0); U=W.U_order
lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
fp=lambda pl,E0: Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),pl,f=W.f_order)),E0,tol=3e-5,it=12)
E0=fp(0.0,0.85*M); print('под-мир R=7.5: 1s %.4f, событий %d, минимальных %d; спин %+.5f   %.0f с'%(E0,len(W.X),int((np.diff(W.ptr)==0).sum()),fp(1.0,E0)-E0,time.time()-T0),flush=True)
t=W.X[:,0]; print('  время под-мира: %.2f–%.2f; минимальные события по времени: %.2f–%.2f'%(t.min(),t.max(),t[np.diff(W.ptr)==0].min(),t[np.diff(W.ptr)==0].max()))
X=Af.make_world(1.0,20.0,7.5); W2=Ru.World(X,1.0,M,20.0,7.5).order_setup(0.6); t2=W2.X[:,0]; m2=np.diff(W2.ptr)==0
print('прямой мир: минимальных %d, по времени %.2f–%.2f'%(m2.sum(),t2[m2].min(),t2[m2].max()))
