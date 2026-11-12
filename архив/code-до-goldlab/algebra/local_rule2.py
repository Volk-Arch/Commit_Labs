"""Замер 7: локальное правило из одного счёта — связи + f(n) на интервалах n ≤ 30 + остановки −m²/ρ. f(n) берётся как среднее точной
поправки ΔK = G(I+bG)⁻¹ − cL по парам с данным n (калибровка по канону — одна таблица чисел на массу). Проверка: рост и ЧАСТОТА свободной
моды (масса) против канона; для сравнения — чистый Джонстон."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, propagate as Pr, hinv as Hv
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=1.0; H,Rc,Rs=12.0,5.0,3.0; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=Rc,Rs=Rs).X; X=X[np.argsort(X[:,0],kind='stable')]; n=len(X)
dt=X[:,None,0]-X[None,:,0]; U=dt*dt-((X[:,None,1:]-X[None,:,1:])**2).sum(2); C=((dt>0)&(U>1e-12)); del dt
Nn=C.astype(np.float32)@C.astype(np.float32); L=(C&(Nn==0)).astype(np.float64); tau=np.sqrt(np.maximum(U,0)); del U
r=np.linalg.norm(X[:,1:],axis=1); t=X[:,0]; inner=r<Rc-1.5; Q=C&inner[:,None]&inner[None,:]; prof=np.exp(-0.45*r); f=np.where(t<0.45,prof,0).astype(complex)
Il,Jl=np.nonzero(L.T)
def growth(phi):
    ed=np.arange(0,H+1e-9,1.0); kk=np.digitize(t,ed)-1; ok=(kk>=0)&(kk<len(ed)-1); cnt=np.bincount(kk[ok],minlength=len(ed)-1)
    amp=np.sqrt(np.bincount(kk[ok],np.abs(prof*phi)[ok]**2,minlength=len(ed)-1)/np.maximum(cnt,1)); tc=0.5*(ed[1:]+ed[:-1]); s=(tc>2)&(tc<H-1)&(cnt>0)
    return float(np.polyfit(tc[s],np.log(amp[s]+1e-300),1)[0])
def freq(phi):
    sh=np.linspace(0,Rc,5); s=np.digitize(r,sh)-1; ed=np.arange(1.0,H-0.3,0.4); kb=np.digitize(t,ed)-1; Y=[]
    for ch in range(4):
        ok=(s==ch)&(kb>=0)&(kb<len(ed)-1); cnt=np.bincount(kb[ok],minlength=len(ed)-1)
        Y.append((np.bincount(kb[ok],phi[ok].real,minlength=len(ed)-1)+1j*np.bincount(kb[ok],phi[ok].imag,minlength=len(ed)-1))/np.maximum(cnt,1))
    om,ga,w=Hv.pencil(np.array(Y),0.4,8); k=(np.abs(om)>0.15)&(np.abs(om)<3)
    return abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
for m in (1.0,0.618,0.382):
    b=-m*m/rho; W=np.where(C,-m*j1(m*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); G=c*L+W
    K=solve_triangular((np.eye(n)+b*G).T,G.T,lower=False,unit_diagonal=True).T; dK=K-c*L; del K
    val=np.zeros((n,n))
    for k in range(0,31):
        q=Q&(Nn==k)
        if q.sum()>20: val[C&(Nn==k)]=dK[q].mean()
    Ic,Jc=np.nonzero((C&(Nn<=30)).T); ph=np.r_[np.ones(len(Il)),val.T[Ic,Jc]/c]
    phiL=Pr.johnston31_respond(n,np.r_[Il,Ic],np.r_[Jl,Jc],rho,m,f,phase=ph); phiJ=Pr.johnston31_respond(n,Il,Jl,rho,m,f); phiC=G@f
    print('m = %.3f: частота / рост — канон %.3f / %+.3f; локальное f(n) %.3f / %+.3f; Джонстон %.3f / %+.3f   %.0f с'%(m,freq(phiC),growth(phiC),freq(phiL),growth(phiL),freq(phiJ),growth(phiJ),time.time()-T0),flush=True)
    print('   f(n)·(1/c): '+' '.join('%d:%+.3f'%(k,val[C&(Nn==k)][0]/c if (C&(Nn==k)).any() else 0) for k in (0,1,2,3,5,8,12,20,30)),flush=True)
    np.save('/home/claude/code/algebra/fn_m%.3f.npy'%m,np.array([val[C&(Nn==k)][0] if (C&(Nn==k)).any() else 0 for k in range(31)]))
