"""Ф5, продолжение: где GPS-τ годится. Пары с τ_GPS > τ_cut — по GPS, ближе к конусу — τ по счёту (здесь его заменяет τ кристалла)."""
import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
W,obs=Ru.observed_world(M); X=W.X; rr=np.linalg.norm(X[:,1:],axis=1); ok=obs['ok']
Rm=Ru.procrustes_check(obs['P'][ok&(rr>1.5)&(rr<8)],X[ok&(rr>1.5)&(rr<8),1:]); Gk=np.c_[obs['T'],obs['P']@Rm]*1.0485
U=W.U_order; lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan; E=0.3167
for tc in (12.0,8.0,5.0):
    E=Af._fixed_point(lambda e: lev(Ru.run_gps(W,Gk,-(2*e*U-U*U),ucut=tc*tc)),E,tol=3e-4); print('τ_cut = %.0f: 1s %.4f (τ по кристаллу 0.3167)   %.0f с'%(tc,E,time.time()-T0),flush=True)
