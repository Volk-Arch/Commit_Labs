"""Алгебра порядка, замер 4: «корень из счёта». Свет 3+1 — это K с K∗K = (счёт), но строгий квадрат равен нулю на связях, и связи (вес c)
— добавочное данное. Связи дают K∗K верно лишь глубоко (замер 1). Ищем поправку света на малых интервалах: K' = c·(L + Σ_b κ_b·[n ∈ b]),
веса κ_b — по одному на группу n, из условия (K'∗K')(y,x) = c²·3π на всех парах с 1 ≤ n ≤ 300 (МНК; сама поправка не зависит от массы).
Затем — масса локально, остановками −m²/ρ (Джонстон), и рост отклика как в grow31. Если рост уходит — локальное правило из одного счёта найдено."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, propagate as Pr
rho=1.0; m=1.0; H,Rc,Rs=12.0,5.0,3.0; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=Rc,Rs=Rs).X; X=X[np.argsort(X[:,0],kind='stable')]; n=len(X)
dt=X[None,:,0]-X[:,None,0]; U=dt*dt-((X[None,:,1:]-X[:,None,1:])**2).sum(2); C=((dt>0)&(U>1e-12)); del dt,U
Cf=C.astype(np.float32); Nn=Cf@Cf; L=(C&(Nn==0)).astype(np.float32); N2=L@L
bins=[(1,1),(2,2),(3,3),(4,5),(6,8),(9,14),(15,30)]
A=[(C&(Nn>=lo)&(Nn<=hi)).astype(np.float32) for lo,hi in bins]
F=[a@L+L@a for a in A]; print('признаки готовы   %.0f с'%(time.time()-T0),flush=True)
r=np.linalg.norm(X[:,1:],axis=1); inner=(r<Rc-1.5)
fit=C&(Nn>=1)&(Nn<=300)&inner[:,None]&inner[None,:]          # пары вдали от края мира; условие на всех n до 300 (поправка живёт на n ≤ 30)
I,J=np.nonzero(fit); y=3*math.pi-N2[I,J]; M=np.stack([f[I,J] for f in F],1)
kap=np.linalg.lstsq(M,y,rcond=None)[0]
for it in range(3):                                          # учесть κ∗κ (вторая степень поправки)
    K1=sum(k*a for k,a in zip(kap,A)); KK=K1@K1; y2=3*math.pi-N2[I,J]-KK[I,J]; kap=np.linalg.lstsq(M,y2,rcond=None)[0]
K1=sum(k*a for k,a in zip(kap,A)); Ltot=L+K1; S=Ltot@Ltot
print('веса поправки κ по группам n:',' '.join('%s:%+.3f'%('%d–%d'%b if b[0]!=b[1] else '%d'%b[0],k) for b,k in zip(bins,kap)),flush=True)
for lo,hi in ((1,3),(3,10),(10,30),(30,100),(100,300)):
    q=C&(Nn>=lo)&(Nn<hi)&inner[:,None]&inner[None,:]
    print('  n∈[%d,%d): (K∗K)/c²·(1/3π) было %.2f, стало %.2f'%(lo,hi,N2[q].mean()/(3*math.pi),S[q].mean()/(3*math.pi)),flush=True)
t=X[:,0]; prof=np.exp(-0.45*r); f=np.where(t<0.45,prof,0).astype(complex)
def growth(phi):
    ed=np.arange(0,H+1e-9,1.0); kk=np.digitize(t,ed)-1; ok=(kk>=0)&(kk<len(ed)-1); cnt=np.bincount(kk[ok],minlength=len(ed)-1)
    amp=np.sqrt(np.bincount(kk[ok],np.abs(prof*phi)[ok]**2,minlength=len(ed)-1)/np.maximum(cnt,1)); tc=0.5*(ed[1:]+ed[:-1]); s=(tc>2)&(tc<H-1)&(cnt>0)
    return float(np.polyfit(tc[s],np.log(amp[s]+1e-300),1)[0])
Il,Jl=np.nonzero(L); print('связи + остановки: рост %+.3f'%growth(Pr.johnston31_respond(n,Il,Jl,rho,m,f)),flush=True)
Ik,Jk=np.nonzero(K1); ph=np.r_[np.ones(len(Il)),K1[Ik,Jk]]
print('«корень из счёта» (связи + κ на n ≤ 30) + остановки: рост %+.3f (пар поправки %d)   %.0f с'%(growth(Pr.johnston31_respond(n,np.r_[Il,Ik],np.r_[Jl,Jk],rho,m,f,phase=ph)),len(Ik),time.time()-T0),flush=True)
for mm in (0.7,0.5):
    print('  m = %.1f: связи %+.3f; корень %+.3f'%(mm,growth(Pr.johnston31_respond(n,Il,Jl,rho,mm,f)),growth(Pr.johnston31_respond(n,np.r_[Il,Ik],np.r_[Jl,Jk],rho,mm,f,phase=ph))),flush=True)
