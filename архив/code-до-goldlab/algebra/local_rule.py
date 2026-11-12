"""Алгебра порядка, замер 6: точное локальное правило. Канон G (связи + Бессель на сравнимых, без остановок) и локальное правило
G = (I − bK)⁻¹K (пропагатор K + остановки b = −m²/ρ) связаны тождеством K = G(I + bG)⁻¹ — обращение треугольной матрицы, точно.
Вопрос: живёт ли поправка ΔK = K − c·L у вершины (малые n) и описывается ли она одним n? Если да — локальное правило из одного счёта:
связи + f(n) на малых интервалах + остановки, без τ и без суммы по всему прошлому."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, propagate as Pr
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=1.0; m=float(sys.argv[1]) if len(sys.argv)>1 else 1.0; H,Rc,Rs=12.0,5.0,3.0; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6)); b=-m*m/rho
X=Wd.gold31(rho,'cylinder',H=H,Rc=Rc,Rs=Rs).X; X=X[np.argsort(X[:,0],kind='stable')]; n=len(X)
dt=X[:,None,0]-X[None,:,0]; U=dt*dt-((X[:,None,1:]-X[None,:,1:])**2).sum(2); C=((dt>0)&(U>1e-12)); del dt   # C[x,y]: y ≺ x (строка — будущее)
Cf=C.astype(np.float64); Nn=(Cf@Cf); L=(C&(Nn==0)).astype(np.float64)
tau=np.sqrt(np.maximum(U,0)); W=np.where(C,-m*j1(m*tau)/(4*np.pi*np.maximum(tau,1e-12)),0.0); del U
G=c*L+W                                       # канон, нижнетреугольная
K=solve_triangular((np.eye(n)+b*G).T,G.T,lower=False,unit_diagonal=True).T   # K(I+bG) = G  →  (I+bG)ᵀKᵀ = Gᵀ
dK=K-c*L
print('m=%.2f, N=%d, пар %d; K = G(I+bG)⁻¹ — %.0f с'%(m,n,int(C.sum()),time.time()-T0),flush=True)
r=np.linalg.norm(X[:,1:],axis=1); inner=r<Rc-1.5; Q=C&inner[:,None]&inner[None,:]
first=-(m*m/rho)*c*c*(3*math.pi-(L@L))
print(' n      пар    ΔK среднее     разброс   первый порядок −(m²/ρ)c²(3π−N2)   доля |ΔK| в сумме')
tot=np.abs(dK[Q]).sum()
for lo,hi in ((0,1),(1,2),(2,3),(3,5),(5,10),(10,30),(30,100),(100,300),(300,1e9)):
    q=Q&(Nn>=lo)&(Nn<hi)
    if q.sum(): print(' [%g,%g) %7d   %+.5f    %.5f    %+.5f    %.3f'%(lo,hi,q.sum(),dK[q].mean(),dK[q].std(),first[q].mean(),np.abs(dK[q]).sum()/tot),flush=True)
t=X[:,0]; prof=np.exp(-0.45*r); f=np.where(t<0.45,prof,0).astype(complex)
def growth(phi):
    ed=np.arange(0,H+1e-9,1.0); kk=np.digitize(t,ed)-1; ok=(kk>=0)&(kk<len(ed)-1); cnt=np.bincount(kk[ok],minlength=len(ed)-1)
    amp=np.sqrt(np.bincount(kk[ok],np.abs(prof*phi)[ok]**2,minlength=len(ed)-1)/np.maximum(cnt,1)); tc=0.5*(ed[1:]+ed[:-1]); s=(tc>2)&(tc<H-1)&(cnt>0)
    return float(np.polyfit(tc[s],np.log(amp[s]+1e-300),1)[0])
phiC=G@f; print('канон: рост %+.3f'%growth(phiC),flush=True)
Il,Jl=np.nonzero(L.T)   # пары (прошлое I, будущее J)
def local(mask_extra,val):
    Ic,Jc=np.nonzero(mask_extra.T); ph=np.r_[np.ones(len(Il)),val.T[Ic,Jc]/c]
    return Pr.johnston31_respond(n,np.r_[Il,Ic],np.r_[Jl,Jc],rho,m,f,phase=ph)
cor=lambda a,bb: abs(np.vdot(a,bb))/np.linalg.norm(a)/np.linalg.norm(bb)
for n0 in (3,10,30,100,1e9):
    mk=C&(Nn>=1)&(Nn<=n0); phi=local(mk,dK); mk0=C&(Nn==0)
    # на связях ΔK тоже есть: учесть его
    Ic,Jc=np.nonzero((mk|mk0).T); ph=np.r_[np.ones(len(Il)),dK.T[Ic,Jc]/c]; phi=Pr.johnston31_respond(n,np.r_[Il,Ic],np.r_[Jl,Jc],rho,m,f,phase=ph)
    print('локальное, точная ΔK на n ≤ %g: рост %+.3f, совпадение с каноном %.4f'%(n0,growth(phi),cor(phi,phiC)),flush=True)
# ΔK как функция одного n (среднее по группе) — правило из одного счёта
fn={}
for k in range(0,31): q=Q&(Nn==k); fn[k]=dK[q].mean() if q.sum()>20 else 0.0
val=np.zeros_like(dK); 
for k,v in fn.items(): val[C&(Nn==k)]=v
Ic,Jc=np.nonzero((C&(Nn<=30)).T); ph=np.r_[np.ones(len(Il)),val.T[Ic,Jc]/c]; phi=Pr.johnston31_respond(n,np.r_[Il,Ic],np.r_[Jl,Jc],rho,m,f,phase=ph)
print('локальное, ΔK = f(n) (одно число на n, n ≤ 30): рост %+.3f, совпадение с каноном %.4f   %.0f с'%(growth(phi),cor(phi,phiC),time.time()-T0),flush=True)
np.save('/home/claude/code/algebra/fn_m%.2f.npy'%m,np.array([fn[k] for k in range(31)]))
