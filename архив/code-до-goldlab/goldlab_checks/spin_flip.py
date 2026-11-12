"""Ф7 без прибора уровней: спин-флип в первом порядке. Пинок «спин вверх» (s); член Паули iσ·∇U рождает «вниз» (p) — первый порядок, без
неподвижной точки и без чтения частот. Сравниваем поле «вниз» при разных r̂ и |∇U| с эталоном (r̂ по координатам, |∇U| — наклон самого поля связей
по истинному r): совпадение (|⟨a,b⟩|/|a||b|) и отношение норм. Канон с вставкой при E (E — уровень без спина), мир R = 7.5 с наблюдателями."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
SX=np.array([[0,1],[1,0]],complex); SY=np.array([[0,-1j],[1j,0]]); SZ=np.array([[1,0],[0,-1]],complex)
sr=lambda v: v[:,0,None,None]*SX+v[:,1,None,None]*SY+v[:,2,None,None]*SZ
def slope(U,dist):
    e=np.linspace(0,8,33); c=(e[1:]+e[:-1])/2; prof=np.array([U[(dist>=e[i])&(dist<e[i+1])].mean() if ((dist>=e[i])&(dist<e[i+1])).sum()>20 else np.nan for i in range(32)]); q=np.isfinite(prof)
    dp=np.gradient(np.interp(c,c[q],prof[q]),c); dp=np.convolve(np.r_[dp[0],dp,dp[-1]],np.ones(3)/3,'valid'); return np.interp(np.nan_to_num(dist),c,np.maximum(dp,0))
for rho in (float(a) for a in (sys.argv[1:] or ['1'])):
    W,obs=Ru.observed_world(M,0.6,7.5,rho=rho); X=W.X; rr=np.linalg.norm(X[:,1:],axis=1); ok=obs['ok']; m8=ok&(rr>1.5)&(rr<6); U=W.U_order; t=X[:,0]
    Rm=Ru.procrustes_check(obs['P'][m8],X[m8,1:]); rg=obs['P']/np.maximum(np.linalg.norm(obs['P'],axis=1),1e-9)[:,None]; rc=X[:,1:]/np.maximum(rr,1e-9)[:,None]
    lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
    E=Af._fixed_point(lambda e: lev(W.run(-(2*e*U-U*U),f=W.f_order)),0.85*M,tol=3e-5,it=10); b=-(2*E*U-U*U)
    def down(rhat,dUv):
        W.at.sr=sr(rhat); at=W.at; Bm=np.ascontiguousarray((b[:,None,None]*at.eye+1j*dUv[:,None,None]*at.sr)/W.rev[:,None,None],dtype=np.complex128)
        f=np.ascontiguousarray(W.f_order*(W.rev.min()/W.rev)[:,None],dtype=np.complex128)
        return Ru._sweep(W.X,W.ptr,W.lk,W.lw,W.ug,W.wg,W.du,f,Bm)[:,1]
    mask=(t>4)&(rr<6); dTrue=slope(U,rr)
    ref=down(rc,dTrue)[mask]
    cases=[('r̂ коорд., |∇U| формула',rc,W.at.dU),('r̂ GPS (в кадре цепей, повёрнут), |∇U| — наклон по истинному r',rg@Rm,dTrue),
           ('r̂ GPS, |∇U| — наклон по радару ядра',rg@Rm,slope(U,obs['D'])),('r̂ GPS, |∇U| — наклон по GPS-радиусу',rg@Rm,slope(U,np.linalg.norm(obs['P'],axis=1)*1.0485)),
           ('r̂ GPS в собственном кадре (без поворота), наклон по истинному r',rg,dTrue)]
    print('ρ=%g: событий %d, 1s %.4f; эталон — r̂ коорд., наклон поля связей по истинному r   %.0f с'%(rho,len(X),E,time.time()-T0),flush=True)
    for nm,rh_,dv in cases:
        a=down(rh_,dv)[mask]; ov=np.vdot(ref,a)/np.linalg.norm(ref)/np.linalg.norm(a)
        print('  %s: совпадение %.3f, отношение норм %.3f'%(nm,abs(ov),np.linalg.norm(a)/np.linalg.norm(ref)),flush=True)
