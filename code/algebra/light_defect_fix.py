"""Алгебра порядка, замер 3: лечится ли «разгон» (§23) счётом путей. Локальное правило Джонстона (связи c, остановка −m²/ρ) в первом
порядке по массе даёт на паре −(m²/ρ)c²·N2(y,x), а должно −m²/(8π) = −(m²/ρ)c²·3π (так в каноне и в непрерывном). Недостача
D = 3π − N2 — дефект света, функция одного n (замер 1). Поправка из самого порядка: на сравнимые пары с n ≤ n_max добавить к
пропагатору −(m²/ρ)c²·(3π − N2(y,x)). Сравнение роста отклика при m = 1 (как в grow31): связи / связи + поправка / канон (связи + Бессель)."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, propagate as Pr
from scipy.special import j1
rho=1.0; m=1.0; H,Rc,Rs=12.0,5.0,3.0; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=Rc,Rs=Rs).X; X=X[np.argsort(X[:,0],kind='stable')]; n=len(X)
dt=X[None,:,0]-X[:,None,0]; U=dt*dt-((X[None,:,1:]-X[:,None,1:])**2).sum(2); C=((dt>0)&(U>1e-12)).astype(np.float32); del dt
Nn=C@C; L=((C>0)&(Nn==0)).astype(np.float32); N2=L@L
print('N=%d; сравнимых пар %d, связей %d   %.0f с'%(n,int(C.sum()),int(L.sum()),time.time()-T0),flush=True)
r=np.linalg.norm(X[:,1:],axis=1); t=X[:,0]; prof=np.exp(-0.45*r); f=np.where(t<0.45,prof,0).astype(complex)
def growth(phi):
    ed=np.arange(0,H+1e-9,1.0); kk=np.digitize(t,ed)-1; ok=(kk>=0)&(kk<len(ed)-1); cnt=np.bincount(kk[ok],minlength=len(ed)-1)
    amp=np.sqrt(np.bincount(kk[ok],np.abs(prof*phi)[ok]**2,minlength=len(ed)-1)/np.maximum(cnt,1)); tc=0.5*(ed[1:]+ed[:-1]); s=(tc>2)&(tc<H-1)&(cnt>0)
    return float(np.polyfit(tc[s],np.log(amp[s]+1e-300),1)[0])
Il,Jl=np.nonzero(L)        # I = прошлое (строка), J = будущее
phiA=Pr.johnston31_respond(n,Il,Jl,rho,m,f); print('A. связи + остановки (Джонстон): рост %+.3f'%growth(phiA),flush=True)
for nmax in (30,100,300):
    sel=(C>0)&(Nn>=1)&(Nn<=nmax); Ic,Jc=np.nonzero(sel); D=3*math.pi-N2[Ic,Jc]
    I=np.r_[Il,Ic]; J=np.r_[Jl,Jc]; ph=np.r_[np.ones(len(Il)),-(m*m/rho)*c*D]
    phiB=Pr.johnston31_respond(n,I,J,rho,m,f,phase=ph); print('B. + поправка счётом путей на парах n ≤ %d (%d пар): рост %+.3f'%(nmax,len(Ic),growth(phiB)),flush=True)
# канон: связи + Бессель на всех сравнимых парах, без остановок
Ic,Jc=np.nonzero(C>0); tau=np.sqrt(np.maximum(U[Ic,Jc],0)); wB=-m*j1(m*tau)/(4*np.pi*tau)
I=np.r_[Il,Ic]; J=np.r_[Jl,Jc]; ph=np.r_[np.ones(len(Il)),wB/c]
phiC=Pr.johnston31_respond(n,I,J,rho,0.0,f,phase=ph); print('C. канон (связи + Бессель, без остановок): рост %+.3f   %.0f с'%(growth(phiC),time.time()-T0),flush=True)
phi0=Pr.johnston31_respond(n,Il,Jl,rho,0.0,f); print('без массы (только свет): рост %+.3f'%growth(phi0),flush=True)
