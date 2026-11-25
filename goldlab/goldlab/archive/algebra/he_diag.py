"""«ГЕЛИЙ» 3+1 ПО КАНОНУ 1+1 (dirac-doc §15–17, fermions.pair_vector): тот же двигатель пары, перенесённый в 3+1, без подкрутки прибора.
1) Каждый электрон в поле ядра-цепочки (правило 5, заряд Z·α_e) — канон: вставка при энергии E (E — собственная частота, неподвижная точка);
   пропагатор «одет» точно: G^U = (I − G·B)⁻¹G.
2) Пара — G^U⊗G^U (свёртка без перебора N⁴); вершина — то же правило 5 между двумя электронами: обмен светом по связям с «зарядом через энергию минус
   потенциал» (векторная связь, как в 1+1): K = −4πα_e·(2(Ē − U₁))(2(Ē − U₂))·½c/ρ² на связанных парах (минус — отталкивание).
3) Прибор — как в 1+1: проекция пары на орбиталь, измеренную на том же кристалле (МНК по слою расстояния на частоте уровня), во времени ядра;
   спектр — пик около 2Ē. Контроль: без вершины пик обязан быть ровно 2Ē. Сверка: сдвиг против первого порядка J = ⟨1s1s|α_e/r₁₂|1s1s⟩ по той же орбитали."""
import sys, math, time, os, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, atom31f as Af, rules31 as Ru, observe as Ob
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=1.0; ae=float(os.environ.get('AE','0.4')); Z=2.0; m=1.0; H=float(os.environ.get('HW','18.0')); R=5.0; Dl=0.4; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min(); r=np.linalg.norm(X[:,1:],axis=1)
Cb=np.zeros((n,n),bool); TAU=np.zeros((n,n),np.float32)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; u=d[...,0]**2-(d[...,1:]**2).sum(-1); Cb[i0:i0+2000]=(d[...,0]>0)&(u>1e-12); TAU[i0:i0+2000]=np.sqrt(np.maximum(u,0))
Cf=Cb.astype(np.float32); L=Cb&((Cf@Cf)==0); del Cf
G=np.where(Cb,-m*j1(m*TAU)/(4*np.pi*np.maximum(TAU,1e-12)),0.0); G[L]+=c; del TAU
Wl=Ru.World(X,rho,m,H,R); g,_=Ru.nucleus(Wl.X,1.0); UW=Wl.field_links(g,Z*ae); o=np.argsort(X[:,0]); io=np.argsort(o); U=UW[io] if not np.allclose(Wl.X,X) else UW
minimal=~(L.any(axis=1)); kp=Z*ae*m; f=np.where(minimal,np.exp(-kp*r),0.0).astype(complex)
print('N=%d, минимальных событий %d; поле ядра U·r (r 2–3) = %.3f (Zα_e = %.2f)   %.0f с'%(n,minimal.sum(),np.mean((U*r)[(r>2)&(r<3)&(t>5)]),Z*ae,time.time()-T0),flush=True)
sel=(t>2.0)&(t<H-1.0)&(r<4.5); om=np.linspace(0.3,1.2,1801)
def dressed(E): return solve_triangular(np.eye(n)-G*(-(2*E*U-U*U)/rho)[None,:],G,lower=True,unit_diagonal=True)
def level(phi,E0):
    S=Ob.spectrum(t[sel],np.exp(-kp*r[sel])*phi[sel],om); pk=Ob.peaks(om,S/S.max(),0.05); return min(pk,key=lambda z: abs(z[0]-E0))[0] if pk else np.nan
E=0.85*m
for it in range(6):                                   # неподвижная точка: частота = энергия вставки
    GU=dressed(E); phi=GU@f; En=level(phi,E); print('  неподвижная точка: E = %.4f → ω = %.4f'%(E,En),flush=True)
    if abs(En-E)<2e-3: E=En; break
    E=0.5*(E+En)
GU=dressed(E); phi=GU@f; E0=level(phi,E)
# орбиталь на кристалле: МНК по слою радиуса на частоте уровня (обе ветви) + медленная часть
sh=np.linspace(0,4.5,10); k_=np.digitize(r,sh)-1; win=(t>2.0)&(t<H-1.0); hk=np.zeros(len(sh)-1,complex)
for k in range(len(sh)-1):
    s=win&(k_==k)
    if s.sum()<8: continue
    A=np.c_[np.exp(1j*E0*t[s]),np.exp(-1j*E0*t[s]),np.ones(s.sum()),t[s]]; hk[k]=np.linalg.lstsq(A,phi[s],rcond=None)[0][0]
hr=np.abs(hk); P=np.where((k_>=0)&(k_<len(hk)),hr[np.clip(k_,0,len(hk)-1)],0.0)
rc=0.5*(sh[1:]+sh[:-1]); dens=hr**2*4*np.pi*rc**2*np.diff(sh); dens/=dens.sum()
J=ae*sum(dens[i]*dens[j]/max(rc[i],rc[j]) for i in range(len(rc)) for j in range(len(rc)))   # сферические плотности: ⟨1/r₁₂⟩ = 1/max(r₁, r₂)
# первый порядок по тому же правилу 5: поле облака 1s, посчитанное по связям, усреднённое по облаку
wcl=np.where((t>3)&(k_>=0)&(k_<len(hk)),hr[np.clip(k_,0,len(hk)-1)]**2,0.0); Tsp=np.ptp(t); rbar=n/(4/3*np.pi*R**3*Tsp)
gcl=wcl*rbar*Tsp/max(wcl.sum(),1e-30); gW=gcl[o] if not np.allclose(Wl.X,X) else gcl; Uee=Wl.field_links(gW,ae); Uee=Uee[io] if not np.allclose(Wl.X,X) else Uee
mJ=(t>6)&(wcl>0); J_links=-(wcl[mJ]*Uee[mJ]).sum()/wcl[mJ].sum()      # отталкивание: знак плюс
print('первый порядок по правилу 5 (поле облака по связям): J_связи = %.4f'%J_links,flush=True)
print('один электрон: E = %.4f (B = %.4f); орбиталь — профиль |h(r)| по слоям: %s; первый порядок J = %.4f   %.0f с'%(E0,m-E0,' '.join('%.2f'%v for v in hr/hr.max()),J,time.time()-T0),flush=True)
# диагностика контроля: произведение одиночных откликов φ(x1)φ(x2) тем же прибором пары
ts_=[]; vs=[]
for x1 in np.nonzero(sel)[0]:
    band=np.nonzero((np.abs(t-t[x1])<Dl/2)&sel)[0]; ts_.append(t[x1]); vs.append((P[x1]*P[band]*phi[x1]*phi[band]).sum())
ts_=np.array(ts_); vs=np.array(vs); ed=np.arange(2.0,H-1.0+1e-9,0.25); kb=np.digitize(ts_,ed)-1; ok=(kb>=0)&(kb<len(ed)-1)
sb=np.bincount(kb[ok],vs[ok].real,len(ed)-1)+1j*np.bincount(kb[ok],vs[ok].imag,len(ed)-1); cnt=np.bincount(kb[ok],minlength=len(ed)-1); tc=0.5*(ed[1:]+ed[:-1]); sb/=np.maximum(cnt,1)
omp=np.linspace(1.0,2.4,2801); Sp=Ob.spectrum(tc,sb,omp); print('произведение φ⊗φ тем же прибором: пики',[(round(a,3),round(b,2)) for a,b in Ob.peaks(omp,Sp/Sp.max(),0.05)][:6],'(2E = %.4f)'%(2*E0),flush=True)
Sp1=Ob.spectrum(tc,np.array([0]*0) if False else sb*0+np.interp(tc,ts_[np.argsort(ts_)],np.array([(P[x]*phi[x]) for x in np.nonzero(sel)[0]])[np.argsort(ts_)].real),np.linspace(0.3,1.2,1801))
