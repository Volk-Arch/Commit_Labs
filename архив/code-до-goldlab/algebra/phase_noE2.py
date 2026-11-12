"""Развилка 3+1, проверка 1 (чтение исправлено): без E связанное состояние сидит на ветви ω < 0 (частица; ветвь ω > 0 — античастица,
её поле отталкивает). Поле — фаза на шагах; сравнение с каноном+E и непрерывной теорией тем же прибором. Две массы, два поля: формула и счёт по связям."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, atom31f as Af, rules31 as Ru, hinv as Hv
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=1.0; Af.AL=0.6; Af.A=0.5; H=14.0; R=5.5; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X)
dt=X[:,None,0]-X[None,:,0]; U2=dt*dt-((X[:,None,1:]-X[None,:,1:])**2).sum(2); C=(dt>0)&(U2>1e-12); del dt
Nn=C.astype(np.float32)@C.astype(np.float32); L=(C&(Nn==0)); del Nn; tau=np.sqrt(np.maximum(U2,0)).astype(np.float32); del U2
r=np.linalg.norm(X[:,1:],axis=1); t=X[:,0]
Wl=Ru.World(X,rho,1.0,H,R); g,_=Ru.nucleus(Wl.X,1.0); UL=Wl.field_links(g,Af.AL); o=np.argsort(X[:,0]); UL=UL[np.argsort(o)] if not np.allclose(Wl.X,X) else UL; del Wl
fields={'формула −α/√(r²+a²)':-Af.AL/np.sqrt(r*r+Af.A**2),'поле из связей (ядро-цепочка)':UL}
def read(phi,at,M):
    Y,dtb=Af.shell_channels(at,phi); om,ga,w=Hv.pencil(Y,dtb,8)
    p=(om<-0.05)&(om>-M)&(np.abs(ga)<0.15); a=(om>0.05)&(om<2*M)&(np.abs(ga)<0.15)
    return (abs(om[np.nonzero(p)[0][0]]) if p.any() else np.nan, ga[np.nonzero(p)[0][0]] if p.any() else np.nan, om[np.nonzero(a)[0][0]] if a.any() else np.nan)
for M in (1.0,0.618):
    b=-M*M/rho; G=np.where(C,-M*j1(M*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); G[L]+=c
    at=Af.Atom(X,rho,M,H,R); f=at.src()[:,0].astype(complex)
    def sweep(Gm,B,U=None):                            # фаза шага считается построчно (без полной матрицы фаз)
        src=f.copy(); phi=np.zeros(n,complex)
        for x in range(n):
            row=Gm[x,:x] if U is None else Gm[x,:x]*np.exp(-0.5j*(U[x]+U[:x])*(t[x]-t[:x]))
            phi[x]=row@src[:x]; src[x]+=B[x]*phi[x]
        return phi
    lev=lambda phi: Af.level_hinv(at,phi) if np.all(np.isfinite(phi)) else np.nan
    K=solve_triangular((np.eye(n)+b*G).T,G.T,lower=False,unit_diagonal=True).T
    E_c=Af.cont_level_hinv(M,R,H)
    for nm,U in fields.items():
        E_A=Af._fixed_point(lambda E: lev(sweep(G,-(2*E*U-U*U)/rho)),0.85*M,tol=1e-4,it=8)
        eB,gB,aB=read(sweep(K,np.full(n,b),U),at,M); eD,gD,aD=read(sweep(G,np.zeros(n),U),at,M)
        print('M=%.3f, %s: непрерывная %.4f | канон+E %.4f | БЕЗ E — шаги K с фазой + остановки %.4f (γ %+.3f; античастица %+.3f) | эйконал %.4f (γ %+.3f)   %.0f с'%(M,nm,E_c,E_A,eB,gB,aB,eD,gD,time.time()-T0),flush=True)
    del K,G
