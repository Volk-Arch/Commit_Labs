"""«ГЕЛИЙ» 3+1 — проверка машины пары без эталона извне: сдвиг пары от отталкивания при малой связи обязан быть ровно первым порядком J,
посчитанным тем же правилом 5 на том же кристалле (поле облака 1s по связям). Ядро фиксировано (Zα = 0.8), меняется только сила обмена λ·α_e.
Тот же канон, что he_pole.py (всё вещественно: G, вставка, G^U — вещественные; память вдвое меньше → мир длиннее).
Прибор: спектр (как he_pole) и гармоническая инверсия (hinv, канон §29) по сигналу пары во времени ядра. Сигналы сохраняются."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, time, os, numpy as np
sys.path.insert(0,_ROOT)
from goldlab import worlds as Wd, rules31 as Ru, observe as Ob, hinv as Hv
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=float(os.environ.get('RHO','1.0')); ae=float(os.environ.get('AE','0.4')); Z=2.0; m=float(os.environ.get('M','1.0')); H=float(os.environ.get('HW','26.0')); R=float(os.environ.get('RC','5.0')); Dl=0.4; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
LAMS=[float(v) for v in os.environ.get('LAMS','0,0.25,0.5,1.0').split(',')]; tag=os.environ.get('TAG','H%g'%H)
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min(); r=np.linalg.norm(X[:,1:],axis=1)
FT=np.float32 if os.environ.get('F32') else np.float64
G=np.zeros((n,n),FT); Cb=np.zeros((n,n),bool)
for i0 in range(0,n,500):
    d=X[i0:i0+500,None,:]-X[None,:,:]; u=d[...,0]**2-(d[...,1:]**2).sum(-1); cb=(d[...,0]>0)&(u>1e-12); Cb[i0:i0+500]=cb
    tau=np.sqrt(np.maximum(u,1e-24)); G[i0:i0+500]=np.where(cb,-m*j1(m*tau)/(4*np.pi*tau),0.0)
del d,u,cb,tau
Cf=Cb.astype(np.float32); L=Cb&((Cf@Cf)==0); del Cf, Cb
G[L]+=c
nb=[np.nonzero(L[i,:])[0] for i in range(n)]; nbT=[[] for _ in range(n)]
for i in range(n):
    for j in nb[i]: nbT[j].append(i)
NB=[np.unique(np.r_[nb[i],np.array(nbT[i],int)]).astype(int) for i in range(n)]
Wl=Ru.World(X,rho,m,H,R); g,_=Ru.nucleus(Wl.X,1.0); same=np.allclose(Wl.X,X); o=np.argsort(X[:,0]); io=np.argsort(o)
UW=Wl.field_links(g,Z*ae); U=UW if same else UW[io]
minimal=~(L.any(axis=1)); del L
kp=Z*ae*m; f=np.where(minimal,np.exp(-kp*r),0.0); Gf=G@f
print('N=%d, H=%g, минимальных %d   %.0f с'%(n,H,minimal.sum(),time.time()-T0),flush=True)
sel=(t>2.0)&(t<H-1.0)&(r<4.5); sh6=np.linspace(0,4.5,7); kk=np.digitize(r,sh6)-1; ed=np.arange(2.0,H-1.0+1e-9,0.25); tc=0.5*(ed[1:]+ed[:-1])
def phi_of(E):
    A=G*(-(-(2*E*U-U*U)/rho)).astype(G.dtype)[None,:]; np.fill_diagonal(A,1.0); return solve_triangular(A,Gf.astype(G.dtype),lower=True,unit_diagonal=True,check_finite=False).astype(np.float64)
def binned(tt,vv):
    kb=np.digitize(tt,ed)-1; ok=(kb>=0)&(kb<len(ed)-1); cnt=np.bincount(kb[ok],minlength=len(ed)-1)
    return (np.bincount(kb[ok],vv[ok].real,len(ed)-1)+1j*np.bincount(kb[ok],vv[ok].imag,len(ed)-1))/np.maximum(cnt,1)
def lev_hinv(phi):
    Y=np.array([binned(t[sel&(kk==k)],phi[sel&(kk==k)].astype(complex)) for k in range(6)])
    om_,ga_,w_=Hv.pencil(Y,0.25,10); msk=(om_>0.45*m)&(om_<1.0*m); i=np.nonzero(msk)[0][0]; return om_[i]
E1=0.9*m; w1=lev_hinv(phi_of(E1)); E2=w1; w2=lev_hinv(phi_of(E2))
for it in range(8):
    F1=w1-E1; F2=w2-E2
    if abs(F2)<1e-5 or F2==F1: break
    E3=E2-F2*(E2-E1)/(F2-F1); E1,w1=E2,w2; E2=E3; w2=lev_hinv(phi_of(E2))
E0=E2; print('один электрон: E0 = %.5f (неподвижная точка, hinv)   %.0f с'%(E0,time.time()-T0),flush=True)
if os.environ.get('ONLY1'): sys.exit()
A=np.eye(n)-G*(-(2*E0*U-U*U)/rho)[None,:]; GU=solve_triangular(A,G,lower=True,unit_diagonal=True,check_finite=False,overwrite_b=True); del A,G
phi=GU@f
print('G^U построен   %.0f с'%(time.time()-T0),flush=True)
# орбиталь на кристалле (как he_pole / crystal_orbitals 1+1)
om=np.linspace(0.3,1.4,2201); Ssp=Ob.spectrum(t[sel],np.exp(-kp*r[sel])*phi[sel],om); levs=[e for e,h in Ob.peaks(om,Ssp/Ssp.max(),0.03)]
if all(abs(e-E0)>0.01 for e in levs): levs.append(E0)
i0=int(np.argmin([abs(e-E0) for e in levs]))
sh=np.linspace(0,4.5,10); k_=np.digitize(r,sh)-1; win=(t>2.0)&(t<H-1.0); hk=np.zeros(len(sh)-1,complex)
for k in range(len(sh)-1):
    s_=win&(k_==k)
    if s_.sum()<3*len(levs)+4: continue
    Am=np.c_[np.exp(1j*np.outer(t[s_],levs)),np.exp(-1j*np.outer(t[s_],levs)),np.ones(s_.sum()),t[s_]]; hk[k]=np.linalg.lstsq(Am,phi[s_],rcond=None)[0][i0]
hr=np.abs(hk); P=np.where((k_>=0)&(k_<len(hk)),np.conj(hk)[np.clip(k_,0,len(hk)-1)],0.0)
wcl=np.where((t>3)&(k_>=0)&(k_<len(hk)),hr[np.clip(k_,0,len(hk)-1)]**2,0.0); Tsp=np.ptp(t); rbar=n/(4/3*np.pi*R**3*Tsp)
gcl=wcl*rbar*Tsp/max(wcl.sum(),1e-30); gW=gcl if same else gcl[o]; Uee=Wl.field_links(gW,ae); Uee=Uee if same else Uee[io]
mJ=(t>6)&(wcl>0); J_links=-(wcl[mJ]*Uee[mJ]).sum()/wcl[mJ].sum()
w2c=2*(E0-U); wq=wcl*w2c; J_kg=-(wq[mJ]*Uee[mJ]).sum()/wq[mJ].sum()
print('уровни: %s; профиль |h|: %s; J_связи = %.4f (вес |h|²), %.4f (вес заряда КГ (E−U)|h|²)   %.0f с'%([round(e,3) for e in levs],' '.join('%.2f'%v for v in hr/hr.max()),J_links,J_kg,time.time()-T0),flush=True)
w2=2*(E0-U); kap=-4*np.pi*ae*0.5*c/rho**2
def pair(lam,blk=256):
    global Ych,Ncnt
    Vm=np.zeros((n,n)); ts_=[]; vs=[]; Ych=np.zeros((36,len(ed)-1)); Ncnt=np.zeros((36,len(ed)-1))
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pb=GU[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n))
        for x1 in range(b0,b1):
            psi=Pb[x1-b0]+(GU[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            S=np.zeros(n)
            if minimal[x1]: S+=f[x1]*f
            if lam!=0:
                lk_=NB[x1]; S[lk_]+=lam*kap*w2[x1]*w2[lk_]*psi[lk_]
            nz=np.nonzero(S)[0]
            if len(nz): Vm[x1,:]=GU[:,nz]@S[nz]
            if sel[x1]:
                band=np.nonzero((np.abs(t-t[x1])<Dl/2)&sel)[0]
                if len(band):
                    ts_.append(t[x1]); vs.append((P[x1]*P[band]*psi[band]).sum())
                    tb=np.digitize(t[x1],ed)-1
                    if 0<=tb<len(ed)-1:
                        ch=np.minimum(kk[x1],kk[band])*6+np.maximum(kk[x1],kk[band]); np.add.at(Ych,(ch,tb),psi[band]); np.add.at(Ncnt,(ch,tb),1)
    return np.array(ts_),np.array(vs)
def read(ts_,vs):
    s=binned(ts_,vs); omp=np.linspace(1.0,2.4,2801); Sp=Ob.spectrum(tc,s,omp); pk=Ob.peaks(omp,Sp/Sp.max(),0.05)
    ps=min(pk,key=lambda z: abs(z[0]-2*E0))[0] if pk else np.nan
    om_,ga_,w_=Hv.pencil(s[None,:],0.25,10); msk=(om_>1.4)&(om_<2.2)
    ph=om_[np.nonzero(msk)[0][0]] if msk.any() else np.nan
    return ps,ph,(om_[:6],ga_[:6],w_[:6]/w_[0])
out={}
for lam in LAMS:
    ts_,vs=pair(lam); np.save('he_lin_%s_lam%g.npy'%(tag,lam),np.c_[ts_,vs.real,vs.imag]); np.save('he_ch_%s_lam%g.npy'%(tag,lam),Ych/np.maximum(Ncnt,1))
    Yc=Ych/np.maximum(Ncnt,1); Yc=Yc[(Ncnt>0).all(1)]
    for K in (8,12,16):
        om_,ga_,w_=Hv.pencil(Yc,0.25,K); msk=(om_>1.5)&(om_<2.1)&(np.abs(ga_)<0.15)
        print('   слои-каналы hinv K=%d: мода пары %s; первые моды %s'%(K,('%.4f'%om_[np.nonzero(msk)[0][0]]) if msk.any() else '—',' '.join('(%.3f,%.3f,%.2f)'%(a,b,w/w_[0]) for a,b,w in zip(om_[:7],ga_[:7],w_[:7]))),flush=True)
    ps,ph,modes=read(ts_,vs); out[lam]=(ps,ph)
    print('λ = %.2f: пик спектра %.4f, hinv %.4f; моды hinv: %s   %.0f с'%(lam,ps,ph,' '.join('(%.3f, γ%.3f, %.2f)'%(a,b,w) for a,b,w in zip(*modes)),time.time()-T0),flush=True)
if 0 in out:
    for lam in LAMS:
        if lam==0: continue
        d1=out[lam][0]-out[0][0]; d2=out[lam][1]-out[0][1]
        print('   λ = %.2f: сдвиг (спектр) %+.4f = %.3f·λJ;  (hinv) %+.4f = %.3f·λJ'%(lam,d1,d1/(lam*J_links),d2,d2/(lam*J_links)),flush=True)
print('ИТОГ: 2E0 = %.4f; J_связи = %.4f; J_КГ = %.4f'%(2*E0,J_links,J_kg),flush=True)
