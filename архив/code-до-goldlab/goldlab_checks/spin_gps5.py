"""Ф7, разбор-3 (|∇U| = U²/α по радарному слою): |∇U| — наклон ТОГО ЖЕ поля из связей; профиль по радарному расстоянию (порядок) против профиля по истинному r (координаты)."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
W,obs=Ru.observed_world(M); X=W.X; rr=np.linalg.norm(X[:,1:],axis=1); ok=obs['ok']; m8=ok&(rr>1.5)&(rr<8)
Rm=Ru.procrustes_check(obs['P'][m8],X[m8,1:]); rh=(obs['P']/np.maximum(np.linalg.norm(obs['P'],axis=1),1e-9)[:,None])@Rm
U=W.U_order
def slope(dist):
    e=np.linspace(0,10,41); c=(e[1:]+e[:-1])/2; prof=np.array([U[(dist>=e[i])&(dist<e[i+1])].mean() if ((dist>=e[i])&(dist<e[i+1])).sum()>20 else np.nan for i in range(40)]); q=np.isfinite(prof)
    dp=np.gradient(np.interp(c,c[q],prof[q]),c); dp=np.convolve(np.r_[dp[0],dp,dp[-1]],np.ones(3)/3,'valid'); return np.interp(dist,c,np.maximum(dp,0)),c,prof
dU_o,c,po=slope(obs['D']); dU_c,_,pc=slope(rr)
for lo,hi in ((0,1),(1,2),(2,4),(4,8)):
    m=(rr>=lo)&(rr<hi); print('r∈[%g,%g): наклон по радару / по истинному r = %.3f'%(lo,hi,dU_o[m].mean()/max(dU_c[m].mean(),1e-12)),flush=True)
SX=np.array([[0,1],[1,0]],complex); SY=np.array([[0,-1j],[1j,0]]); SZ=np.array([[1,0],[0,-1]],complex)
sr_g=rh[:,0,None,None]*SX+rh[:,1,None,None]*SY+rh[:,2,None,None]*SZ; sr_c=W.at.sr.copy()
lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
fp=lambda pl,dU,E0: Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),pl,f=W.f_order,dU=dU)),E0,tol=5e-5,it=10)
E=0.31670; D=obs['D']; e=np.linspace(0,10,41); c=(e[1:]+e[:-1])/2
prof=np.array([U[(D>=e[k])&(D<e[k+1])].mean() if ((D>=e[k])&(D<e[k+1])).sum()>20 else np.nan for k in range(40)]); q=np.isfinite(prof)
dU_q=np.interp(D,c[q],prof[q])**2/Af.AL       # Гаусс: |∇U| = U²/α — сила поля из самого поля (без производной)
for lo,hi in ((0,1),(1,2),(2,4),(4,8)):
    m=(rr>=lo)&(rr<hi); print('r∈[%g,%g): U²/α по радарному слою / наклон по истинному r = %.3f'%(lo,hi,dU_q[m].mean()/max(dU_c[m].mean(),1e-12)),flush=True)
W.at.sr=sr_g; print('спин: r̂ GPS, |∇U| = Ū(D)²/α: %+.5f (по истинному r +0.01002)   %.0f с'%(fp(1.0,dU_q,E)-E,time.time()-T0),flush=True)
