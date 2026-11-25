"""Атом из порядка на малой области (R = 7.5, только прошлое области чтения) при ρ = 1 и 2: сходится ли с плотностью канон с наблюдателями.
Уровень 1s — координатный и радарный прибор; спин — член Паули с r̂ из GPS (|∇U| — формула, как в observers31) и с координатным r̂."""
import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
SX=np.array([[0,1],[1,0]],complex); SY=np.array([[0,-1j],[1j,0]]); SZ=np.array([[1,0],[0,-1]],complex)
for rho in (float(a) for a in sys.argv[1:] or ['1','2']):
    W,obs=Ru.observed_world(M,0.6,7.5,rho=rho); X=W.X; rr=np.linalg.norm(X[:,1:],axis=1); ok=obs['ok']; m8=ok&(rr>1.5)&(rr<6)
    Rm=Ru.procrustes_check(obs['P'][m8],X[m8,1:]); rh=(obs['P']/np.maximum(np.linalg.norm(obs['P'],axis=1),1e-9)[:,None])@Rm
    cs=np.median((rh*X[:,1:]).sum(1)[m8]/rr[m8]); U=W.U_order
    lev_c=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
    E_c=Af._fixed_point(lambda E: lev_c(W.run(-(2*E*U-U*U),f=W.f_order)),0.85*M,tol=1e-4,it=8)
    E_r=Af._fixed_point(lambda E: Ru.level_radar(W,W.run(-(2*E*U-U*U),f=W.f_order),obs),E_c,tol=1e-4,it=8)
    fp=lambda E0: Af._fixed_point(lambda E: lev_c(W.run(-(2*E*U-U*U),1.0,f=W.f_order)),E0,tol=5e-5,it=10)
    S_c=fp(E_c)-E_c; W.at.sr=(rh[:,0,None,None]*SX+rh[:,1,None,None]*SY+rh[:,2,None,None]*SZ)*ok[:,None,None]; S_g=fp(E_c)-E_c
    print('ρ = %g: событий %d (большой мир %d); GPS cos %.3f у %.0f%%; 1s координатный %.4f, радарный %.4f (непр. 0.3079); спин r̂ коорд. %+.5f, r̂ GPS %+.5f   %.0f с'%(rho,len(X),obs['nbig'],cs,100*ok.mean(),E_c,E_r,S_c,S_g,time.time()-T0),flush=True)
