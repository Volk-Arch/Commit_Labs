"""Развилка 3+1, шаг 2: спин как ориентация уголка (по образцу 1+1, dirac-doc §12.2) — без σ·∇U и без E.
Шаг пропагатора y → x (сравнимая пара с уголками z: y ⋖ z ⋖ x) несёт не скалярную фазу, а матрицу 2×2: фазы поля вдоль двух световых ног
Φ_z = ½(U_y+U_z)ΔT_yz + ½(U_z+U_x)ΔT_zx; средняя фаза Φ̄ — общая, а «диполь» фаз по сфере уголков d = ⟨n̂_z(Φ_z − Φ̄)⟩ поворачивает спин:
M = e^{−iΦ̄}·exp(−iσ·d), n̂_z — направление уголка от середины пары. Без поля M = 1 (спин свободной частицы не трогается).
Сравнение: тот же атом без E (скалярная фаза на шагах) + вставка Паули iσ·∇U в событиях; непрерывная теория КГ + Паули тем же прибором.
Проверка механизма — направления уголков и время шага пока по координатам (дальше — радар/GPS)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, time, numpy as np, numba
sys.path.insert(0,_ROOT)
from goldlab import worlds as Wd, atom31f as Af
from scipy.special import j1
rho=1.0; Af.AL=0.6; Af.A=0.5; H=14.0; R=5.5; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
M=float(sys.argv[1]) if len(sys.argv)>1 else 0.618
XB=Wd.gold31(rho,'cylinder',H=H+8.0,Rc=R,Rs=50.0).X; XB=XB[np.argsort(XB[:,0],kind='stable')]
X=np.ascontiguousarray(XB[XB[:,0]>=8.0]); X[:,0]-=X[:,0].min(); n=len(X)
dt=X[:,None,0]-X[None,:,0]; U2=dt*dt-((X[:,None,1:]-X[None,:,1:])**2).sum(2); C=(dt>0)&(U2>1e-12); del dt
Nn=C.astype(np.float32)@C.astype(np.float32); L=(C&(Nn==0)); del Nn
tau=np.sqrt(np.maximum(U2,0)); del U2
G=np.where(C,-M*j1(M*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); del tau; G[L]+=c; del C
ptr=np.zeros(n+1,np.int64); rows=[np.nonzero(L[x])[0] for x in range(n)]; ptr[1:]=np.cumsum([len(r_) for r_ in rows]); lk=np.concatenate(rows).astype(np.int64); del L
r=np.linalg.norm(X[:,1:],axis=1); U=-Af.AL/np.sqrt(r*r+Af.A**2); dU=Af.AL*r/(r*r+Af.A**2)**1.5
rh=X[:,1:]/np.maximum(r,1e-9)[:,None]
print('M=%g, N=%d, связей %d (в среднем %.0f на событие)   %.0f с'%(M,n,len(lk),len(lk)/n,time.time()-T0),flush=True)
@numba.njit
def sweep(X,G,ptr,lk,f,U,mode,sgn,pauli,dU,rh,nmin):
    """mode 0 — скалярная фаза; 1 — матрица уголков. pauli — вставка iσ·∇U в событиях (2×2)."""
    n=X.shape[0]; phi=np.zeros((n,2),np.complex128); src=f.copy()
    cnt=np.zeros(n); s1=np.zeros(n); sn=np.zeros((n,3)); snp=np.zeros((n,3)); touched=np.zeros(n,np.int64)
    for x in range(n):
        nt=0
        if mode>=1:
            for e in range(ptr[x],ptr[x+1]):
                z=lk[e]
                for e2 in range(ptr[z],ptr[z+1]):
                    y=lk[e2]
                    if cnt[y]==0: touched[nt]=y; nt+=1
                    ph=0.5*(U[y]+U[z])*(X[z,0]-X[y,0])+0.5*(U[z]+U[x])*(X[x,0]-X[z,0])
                    mx=0.5*(X[x,1]+X[y,1]); my=0.5*(X[x,2]+X[y,2]); mz=0.5*(X[x,3]+X[y,3])
                    vx=X[z,1]-mx; vy=X[z,2]-my; vz=X[z,3]-mz; nv=math.sqrt(vx*vx+vy*vy+vz*vz)+1e-12
                    vx/=nv; vy/=nv; vz/=nv
                    cnt[y]+=1; s1[y]+=ph; sn[y,0]+=vx; sn[y,1]+=vy; sn[y,2]+=vz; snp[y,0]+=vx*ph; snp[y,1]+=vy*ph; snp[y,2]+=vz*ph
        a0=0j; a1=0j
        for y in range(x):
            g=G[x,y]
            if g==0.0: continue
            if mode>=1 and cnt[y]>=nmin:
                pb=s1[y]/cnt[y]; dx=sgn*(snp[y,0]-pb*sn[y,0])/cnt[y]; dy=sgn*(snp[y,1]-pb*sn[y,1])/cnt[y]; dz=sgn*(snp[y,2]-pb*sn[y,2])/cnt[y]
                d=math.sqrt(dx*dx+dy*dy+dz*dz); co=math.cos(d); si=math.sin(d)/d if d>1e-12 else 1.0
                if mode==2: pb=0.5*(U[x]+U[y])*(X[x,0]-X[y,0])      # общая фаза — по прямой (как у скаляра), уголки дают только спин
                e0=complex(math.cos(pb),-math.sin(pb))*g
                # exp(−iσ·d) = cos d − i (σ·d) sin d / d
                m00=complex(co,-si*dz); m01=complex(-si*dy,-si*dx); m10=complex(si*dy,-si*dx); m11=complex(co,si*dz)
                s0=src[y,0]; s_1=src[y,1]
                a0+=e0*(m00*s0+m01*s_1); a1+=e0*(m10*s0+m11*s_1)
            else:
                pb=0.5*(U[x]+U[y])*(X[x,0]-X[y,0]); e0=complex(math.cos(pb),-math.sin(pb))*g
                a0+=e0*src[y,0]; a1+=e0*src[y,1]
        phi[x,0]=a0; phi[x,1]=a1
        if pauli!=0.0:   # B = pauli·i(σ·r̂)|∇U|/ρ
            b=pauli*dU[x]; nx=rh[x,0]; ny=rh[x,1]; nz=rh[x,2]
            src[x,0]+=1j*b*(nz*a0+complex(nx,-ny)*a1); src[x,1]+=1j*b*(complex(nx,ny)*a0-nz*a1)
        for k in range(nt): y=touched[k]; cnt[y]=0; s1[y]=0; sn[y,:]=0; snp[y,:]=0
    return phi
at=Af.Atom(X,rho,M,H,R); f=np.zeros((n,2),complex); f[:,0]=at.src()[:,0]
lev=lambda phi: Af.level_hinv(at,np.conj(phi[:,0])) if np.all(np.isfinite(phi)) else np.nan
# Первый порядок: спин-флип. Пинок «спин вверх» (s-волна); член спина рождает компоненту «вниз» (p-волна) — в первом порядке, без чтения уровней.
mask=(X[:,0]>3)&(r<5)
P=sweep(X,G,ptr,lk,f,U,0,1.0,1.0,dU,rh,3)[:,1][mask]
for sgn in (1.0,-1.0):
    Kd=sweep(X,G,ptr,lk,f,U,2,sgn,0.0,dU,rh,3)[:,1][mask]; ov=np.vdot(P,Kd)/np.linalg.norm(P)/np.linalg.norm(Kd)
    print('M=%g: компонента «вниз» — уголки (знак %+d) против вставки Паули: |совпадение| %.4f, фаза %+.2f рад, отношение норм %.3f'%(M,sgn,abs(ov),np.angle(ov),np.linalg.norm(Kd)/np.linalg.norm(P)),flush=True)
up=sweep(X,G,ptr,lk,f,U,0,1.0,0.0,dU,rh,3)[:,0][mask]; print('   доля «вниз» к «вверх» (Паули): %.4f'%(np.linalg.norm(P)/np.linalg.norm(up)),flush=True)
