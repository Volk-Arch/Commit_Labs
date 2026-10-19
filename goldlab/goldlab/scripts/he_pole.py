"""«ГЕЛИЙ» 3+1 ПО КАНОНУ 1+1 (dirac-doc §15–17, fermions.pair_vector): тот же двигатель пары, перенесённый в 3+1, без подкрутки прибора.
1) Каждый электрон в поле ядра-цепочки (правило 5, заряд Z·α_e) — канон: вставка при энергии E (E — собственная частота, неподвижная точка);
   пропагатор «одет» точно: G^U = (I − G·B)⁻¹G.
2) Пара — G^U⊗G^U (свёртка без перебора N⁴); вершина — то же правило 5 между двумя электронами: обмен светом по связям с «зарядом через энергию минус
   потенциал» (векторная связь, как в 1+1): K = −4πα_e·(2(Ē − U₁))(2(Ē − U₂))·½c/ρ² на связанных парах (минус — отталкивание).
3) Прибор — как в 1+1: проекция пары на орбиталь, измеренную на том же кристалле (МНК по слою расстояния на частоте уровня), во времени ядра;
   спектр — пик около 2Ē. Контроль: без вершины пик обязан быть ровно 2Ē. Сверка: сдвиг против первого порядка J = ⟨1s1s|α_e/r₁₂|1s1s⟩ по той же орбитали."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, time, os, numpy as np
sys.path.insert(0,_ROOT)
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
# орбиталь на кристалле — как crystal_orbitals в 1+1: МНК по слою радиуса на частотах ВСЕХ найденных уровней (обе ветви) + медленная часть;
# проектор — комплексно сопряжённая амплитуда уровня E0 (не модуль)
Ssp=Ob.spectrum(t[sel],np.exp(-kp*r[sel])*phi[sel],om); levs=[e for e,h in Ob.peaks(om,Ssp/Ssp.max(),0.03)]
if all(abs(e-E0)>0.01 for e in levs): levs.append(E0)
i0=int(np.argmin([abs(e-E0) for e in levs])); print('уровни одного электрона на кристалле:',[round(e,3) for e in levs],flush=True)
sh=np.linspace(0,4.5,10); k_=np.digitize(r,sh)-1; win=(t>2.0)&(t<H-1.0); hk=np.zeros(len(sh)-1,complex)
for k in range(len(sh)-1):
    s_=win&(k_==k)
    if s_.sum()<3*len(levs)+4: continue
    A=np.c_[np.exp(1j*np.outer(t[s_],levs)),np.exp(-1j*np.outer(t[s_],levs)),np.ones(s_.sum()),t[s_]]; hk[k]=np.linalg.lstsq(A,phi[s_],rcond=None)[0][i0]
hr=np.abs(hk); P=np.where((k_>=0)&(k_<len(hk)),np.conj(hk)[np.clip(k_,0,len(hk)-1)],0.0)
rc=0.5*(sh[1:]+sh[:-1]); dens=hr**2*4*np.pi*rc**2*np.diff(sh); dens/=dens.sum()
J=ae*sum(dens[i]*dens[j]/max(rc[i],rc[j]) for i in range(len(rc)) for j in range(len(rc)))   # сферические плотности: ⟨1/r₁₂⟩ = 1/max(r₁, r₂)
# первый порядок по тому же правилу 5: поле облака 1s, посчитанное по связям, усреднённое по облаку
wcl=np.where((t>3)&(k_>=0)&(k_<len(hk)),hr[np.clip(k_,0,len(hk)-1)]**2,0.0); Tsp=np.ptp(t); rbar=n/(4/3*np.pi*R**3*Tsp)
gcl=wcl*rbar*Tsp/max(wcl.sum(),1e-30); gW=gcl[o] if not np.allclose(Wl.X,X) else gcl; Uee=Wl.field_links(gW,ae); Uee=Uee[io] if not np.allclose(Wl.X,X) else Uee
mJ=(t>6)&(wcl>0); J_links=-(wcl[mJ]*Uee[mJ]).sum()/wcl[mJ].sum()      # отталкивание: знак плюс
print('первый порядок по правилу 5 (поле облака по связям): J_связи = %.4f'%J_links,flush=True)
print('один электрон: E = %.4f (B = %.4f); орбиталь — профиль |h(r)| по слоям: %s; первый порядок J = %.4f   %.0f с'%(E0,m-E0,' '.join('%.2f'%v for v in hr/hr.max()),J,time.time()-T0),flush=True)
GT=GU.T.copy()
def pair(on,blk=256):
    Vm=np.zeros((n,n),complex); ts_=[]; vs=[]
    w2=2*(E0-U)
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pb=GU[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n),complex)
        for x1 in range(b0,b1):
            psi=Pb[x1-b0]+(GU[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            S=np.zeros(n,complex)
            if minimal[x1]: S+=f[x1]*f
            if on:
                lk_=np.nonzero(L[x1,:]|L[:,x1])[0]; S[lk_]+=-4*np.pi*ae*w2[x1]*w2[lk_]*0.5*c/rho**2*psi[lk_]
            nz=np.nonzero(S)[0]
            if len(nz): Vm[x1,:]=S[nz]@GT[nz,:]
            band=np.nonzero((np.abs(t-t[x1])<Dl/2)&sel)[0]
            if sel[x1] and len(band): ts_.append(t[x1]); vs.append((P[x1]*P[band]*psi[band]).sum())
    ts_=np.array(ts_); vs=np.array(vs); ed=np.arange(2.0,H-1.0+1e-9,0.25); kb=np.digitize(ts_,ed)-1; ok=(kb>=0)&(kb<len(ed)-1)
    s=np.bincount(kb[ok],vs[ok].real,len(ed)-1)+1j*np.bincount(kb[ok],vs[ok].imag,len(ed)-1); cnt=np.bincount(kb[ok],minlength=len(ed)-1); tc=0.5*(ed[1:]+ed[:-1])
    s=s/np.maximum(cnt,1); omp=np.linspace(1.0,2.4,2801); Sp=Ob.spectrum(tc,s,omp); pk=Ob.peaks(omp,Sp/Sp.max(),0.05)
    return min(pk,key=lambda z: abs(z[0]-2*E0))[0] if pk else np.nan, pk
E2off,pk0=pair(False); print('пара без вершины: пик %.4f (обязан быть 2E = %.4f); пики %s   %.0f с'%(E2off,2*E0,[(round(a,3),round(b,2)) for a,b in pk0[:6]],time.time()-T0),flush=True)
E2on,pk1=pair(True); print('пара с отталкиванием: пик %.4f; пики %s   %.0f с'%(E2on,[(round(a,3),round(b,2)) for a,b in pk1[:6]],time.time()-T0),flush=True)
dE=E2on-E2off; print('ИТОГ: Z=2, α_e=%.2f: сдвиг от отталкивания %+.4f, первый порядок J(кулон) = %+.4f, J(связи) = %+.4f (отношение к J(связи) %.2f); B(He) = %.4f, 2B(одного) = %.4f, B(He)/2B = %.3f (точн. нерелят. 0.726, первый порядок 0.6875)'%(
    ae,dE,J,J_links,dE/J_links if J_links else np.nan,2*m-E2on,2*(m-E0),(2*m-E2on)/(2*(m-E0))),flush=True)
