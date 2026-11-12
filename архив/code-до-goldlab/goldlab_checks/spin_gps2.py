"""Ф7, разбор расхождения: на мире observed_world (H=56) четыре сочетания r̂ (координаты / GPS) × |∇U| (формула / из порядка), неподвижная точка с допуском 5e-5."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
W,obs=Ru.observed_world(M); X=W.X; rr=np.linalg.norm(X[:,1:],axis=1); ok=obs['ok']; m8=ok&(rr>1.5)&(rr<8)
Rm=Ru.procrustes_check(obs['P'][m8],X[m8,1:]); rh=(obs['P']/np.maximum(np.linalg.norm(obs['P'],axis=1),1e-9)[:,None])@Rm
U=W.U_order; D=obs['D']; g=np.isfinite(D); e=np.linspace(0,10,41); c=(e[1:]+e[:-1])/2
prof=np.array([U[g&(D>=e[i])&(D<e[i+1])].mean() for i in range(40)]); q=np.isfinite(prof)
dp=np.gradient(np.interp(c,c[q],prof[q]),c); dp=np.convolve(np.r_[dp[0],dp,dp[-1]],np.ones(3)/3,'valid'); dU_o=np.interp(D,c,np.maximum(dp,0))
for lo,hi in ((0,1),(1,2),(2,4),(4,8)):
    m=(rr>=lo)&(rr<hi); print('r∈[%g,%g): |∇U| из порядка / формула = %.3f'%(lo,hi,dU_o[m].mean()/W.at.dU[m].mean()),flush=True)
SX=np.array([[0,1],[1,0]],complex); SY=np.array([[0,-1j],[1j,0]]); SZ=np.array([[1,0],[0,-1]],complex)
sr_g=rh[:,0,None,None]*SX+rh[:,1,None,None]*SY+rh[:,2,None,None]*SZ; sr_c=W.at.sr.copy()
lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
fp=lambda pl,dU,E0: Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),pl,f=W.f_order,dU=dU)),E0,tol=5e-5,it=10)
E=fp(0.0,None,0.85*M); print('1s без спина: %.5f   %.0f с'%(E,time.time()-T0),flush=True)
for nm,sr,dU in (('r̂ коорд., ∇U формула',sr_c,None),('r̂ коорд., ∇U из порядка',sr_c,dU_o),('r̂ GPS, ∇U формула',sr_g,None),('r̂ GPS, ∇U из порядка',sr_g,dU_o)):
    W.at.sr=sr; print('спин, %s: %+.5f   %.0f с'%(nm,fp(1.0,dU,E)-E,time.time()-T0),flush=True)
