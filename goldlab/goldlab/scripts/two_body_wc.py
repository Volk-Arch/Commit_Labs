"""Ф8, второй шаг: взаимодействие — обмен светом по связям между событиями двух частиц (модель Вика–Каткоски: скаляры, обменивающиеся безмассовым скаляром), а не мгновенная вставка.
Ядро на паре K(x1,x2) = λ·½c·([x2 ⋖ x1] + [x1 ⋖ x2])/ρ², λ = 16π·m1·m2·α (нерелятивистский предел — Кулон с α). Вещественно, без i.
(Ниже — прежнее описание марша.)
: две частицы на порядке P×P, свободно — G1⊗G2 (у каждой своя масса), взаимодействие — вставка на парах
почти одновременных событий |t1 − t2| < Δ/2 (окно по часам центра масс), B = κ·4·m1·m2·V(r12)/(ρ²Δ). Марш по x1 (внешний), строка ψ(x1,·) =
Σ G1(x1,y1)·V(y1,·), V(y1,·) = S(y1,·)G2ᵀ; S живёт в полосе одновременности — стоимость ~N³/2 в BLAS, а не N⁴.
Проверка: связь пары против одной частицы приведённой массы μ в том же поле, тем же прибором (малый мир, плотные матрицы)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, time, numpy as np
sys.path.insert(0,_ROOT)
from goldlab.world import regions as Wd
from goldlab.instruments import hinv as Hv
from scipy.special import j1
LS=float(__import__('os').environ.get('LS','1.0')); rho=float(__import__('os').environ.get('RHO','1.0')); al=float(__import__('os').environ.get('ALPHA','0.8')); a=0.5; H=float(__import__('os').environ.get('HH','12.0')); R=float(__import__('os').environ.get('RR','5.0')); Dl=0.4; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min()
Cb=np.zeros((n,n),bool)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; Cb[i0:i0+2000]=((d[...,0]>0)&(d[...,0]**2-(d[...,1:]**2).sum(-1)>1e-12))
Cf=Cb.astype(np.float32); L=Cb&((Cf@Cf)==0); del Cf
TAU=np.zeros((n,n),np.float32)
for i0 in range(0,n,2000):
    d=X[i0:i0+2000,None,:]-X[None,:,:]; TAU[i0:i0+2000]=np.sqrt(np.maximum(d[...,0]**2-(d[...,1:]**2).sum(-1),0))
if __import__('os').environ.get('TAU_COUNT','0')=='1':
    Ncnt=(Cb.astype(np.float32)@Cb.astype(np.float32)); TAU=(24*(Ncnt+0.5)/(math.pi*rho))**0.25; TAU[~Cb]=0; del Ncnt
r=np.linalg.norm(X[:,1:],axis=1)
def Gm(m):
    G=np.where(Cb,-m*j1(m*TAU)/(4*np.pi*np.maximum(TAU,1e-12)),0.0); G[L]+=c; return G       # G[x,y], y ≺ x
from goldlab.instruments.field import nucleus, field_links      # поле ядра — счёт событий ядра по связям (instruments.field)
def nucleus_count_field(lamg=0.75):
    """ЧИСТОЕ счётное поле ядра (§690, ρ-КОВАРИАНТНО проверено §724: U·r −0.713 ρ=1 / −0.711 ρ=2): сумма пропагаторного хвоста
    по ВСЕЙ трубке ядра r<1 с зарядом g(y) (число событий трубки растёт с ρ → компенсация), τ̂ ИЗ СЧЁТА (TAU_COUNT=1):
    U(x)=−α/ρ·Σ_{y≺x} g(y)·ΛJ₁(Λτ̂)/τ̂, Λ=lamg·ρ^{1/4}. НЕ field_links ∝1/√ρ (§689). Цепная версия (longest_chain) НЕ ковариантна —
    цепь цилиндра ~15 временных слоёв не уплотняется с ρ; трубковая сумма ковариантна. Нормировка −α/ρ (4π сокращается с пропагатором)."""
    gN,_=nucleus(X,1.0); nuc=np.nonzero(r<1.0)[0]; lam=lamg*rho**0.25
    tail=np.where(Cb,lam*j1(lam*TAU)/np.maximum(TAU,1e-12),0.0)              # TAU — счётный интервал (TAU_COUNT=1)
    return -al*(tail[:,nuc]*gN[nuc][None,:]).sum(1)/rho
o=np.argsort(X[:,0]); Xs=np.ascontiguousarray(X[o]); g,_=nucleus(Xs,1.0)
if __import__('os').environ.get('FIELD','links')=='count':
    UL=nucleus_count_field(float(__import__('os').environ.get('LAMG','0.75'))); _ft='счёт (count_field31)'
else:
    ULs=field_links(Xs,rho,g,al); UL=np.empty_like(ULs); UL[o]=ULs; _ft='связи (field_links ∝1/√ρ)'
print('N=%d; поле ядра [%s] у r∈[2,3]: U·r = %.3f (α = %.2f)   %.0f с'%(n,_ft,np.mean((UL*r)[(r>2)&(r<3)&(t>4)]),al,time.time()-T0),flush=True)
def read(Y,dtb,target,tag,lo=0.7,hi=2.0):
    k0=int(1.5/dtb); om,ga,w=Hv.pencil(Y[:,k0:-1],dtb,10); ok=(np.abs(om)>lo*target)&(np.abs(om)<hi*target)&(np.abs(ga)<0.3)
    print('      %s моды: '%tag+' '.join('%+.3f/%+.2f/%.2g'%(o,g,a_) for o,g,a_ in zip(om,ga,w)),flush=True)
    return abs(om[np.nonzero(ok)[0][0]]) if ok.any() else np.nan
def chan(vals,dist,tim,nsh=5,Rmax=5.0,dtb=float(__import__("os").environ.get("DTB","0.5"))):
    sh=np.linspace(0,Rmax,nsh+1); nb=int(tim.max()/dtb)+1; kb=np.minimum((tim/dtb).astype(int),nb-1); b=np.digitize(dist,sh)-1; ok=(b>=0)&(b<nsh)
    Y=np.zeros((nsh,nb),complex); C_=np.zeros((nsh,nb)); np.add.at(Y,(b[ok],kb[ok]),vals[ok]); np.add.at(C_,(b[ok],kb[ok]),1)
    return Y/np.maximum(C_,1)*(4/3*np.pi*(sh[1:]**3-sh[:-1]**3))[:,None], dtb
def single(m,coupled,ref=None):
    G=Gm(m); V=UL; B=-2*m*V/rho if coupled else np.zeros(n)
    src=np.where(t<0.45,np.exp(-al*m*r),0).astype(complex); phi=np.zeros(n,complex)
    for x in range(n): phi[x]=G[x,:x]@src[:x]; src[x]+=B[x]*phi[x]
    Y,dtb=chan(phi,r,t); return read(Y,dtb,ref or m,'одна μ=%.3f%s'%(m,' +поле' if coupled else ''),*((0.6,0.999) if ref else (0.7,2.0)))
def pair(m1,m2,coupled,kap=1j,blk=256,ref=None,vtx=None,raw=False):
    vtx=m1*m2 if vtx is None else vtx                                  # vtx=E1·E2 — векторная вершина (§17); default m1·m2 (ω≈m)
    G1=Gm(m1); G2T=Gm(m2).T.copy(); Vm=np.zeros((n,n),complex)          # Vm[y1,:] = S(y1,·)G2ᵀ
    vals=[]; dists=[]; tims=[]
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pblk=G1[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n),complex)
        for x1 in range(b0,b1):
            psi=Pblk[x1-b0]+(G1[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            band=np.nonzero(np.abs(t-t[x1])<Dl/2)[0]
            r12=np.linalg.norm(X[band,1:]-X[x1,1:],axis=1)
            S=np.zeros(len(band),complex)
            if t[x1]<0.45: S+=np.exp(-al*m1*r[x1])*np.where(t[band]<0.45,np.exp(-al*m2*r[band]),0)
            lk_=np.nonzero(L[x1,:]|L[:,x1])[0]
            Vm[x1,:]=S@G2T[band,:]
            if coupled: Vm[x1,:]+=(LS*16*np.pi*vtx*al*0.5*c/rho**2*psi[lk_])@G2T[lk_,:]
            vals.append(psi[band]); dists.append(r12); tims.append(0.5*(t[x1]+t[band]))
    Y,dtb=chan(np.concatenate(vals),np.concatenate(dists),np.concatenate(tims))
    if raw: return Y,dtb
    return read(Y,dtb,ref or (m1+m2),'пара %.3f+%.3f%s'%(m1,m2,' +поле' if coupled else ''),*((0.6,0.999) if ref else (0.7,2.0)))
def pair_collect(m1,m2,coupled=False,Tmax=4.0,vtx=None):
    """Collect-сумма ВЕСОВ пропагатора пары (§718, принцип propagator31.collect верен): D(z)=Σ_{y≺x} w[x,y]·e^{−zΔt}, w=G1·G2 (покой K=0).
    ◐ ЧАСТИЧНО: полюсный фит свободной пары ✗ — свободная пара при K=0 есть ПОРОГ/разрез от m1+m2, не изолированный полюс
    (fit_tail ω=0, парная модель g² ω=4.88 vs 2.0). Читать надо полюс СВЯЗАННОЙ пары ниже порога ПОЛНОЙ обменной лестницей (не одно звено)."""
    from goldlab.instruments.dispersion import zgrid
    from scipy.optimize import least_squares
    vtx=m1*m2 if vtx is None else vtx
    G1=Gm(m1); G2=Gm(m2); ii,jj=np.nonzero(Cb); T=X[ii,0]-X[jj,0]; ok=(T>1e-9)&(T<Tmax)
    w=G1[ii,jj]*G2[ii,jj]                                   # вес свободной пары покоя (произведение пропагаторов)
    if coupled:
        Lw=np.zeros((n,n)); lk=np.nonzero(L)
        Lw[lk]=LS*16*np.pi*vtx*al*0.5*c/rho**2              # ядро обмена на связях [x2⋖x1]+[x1⋖x2]
        Kw=(G1*Lw)@G2                                       # одно звено лестницы (приближение покоя)
        w=w+(G1[ii,jj]*Kw[ii,jj]*G2[ii,jj])
    z=zgrid(Omax=5.0,sig=(0.5,0.8,1.2),nO=26)
    D=(w[ok,None]*np.exp(-np.outer(T[ok],z))).sum(0)
    # парная модель: произведение двух хвостов покоя g(t)=(sin wt/w−t), полюс пары при 2w (равные массы); фит w
    tf=np.linspace(1e-9,Tmax,1501); EZ=np.exp(-np.outer(z,tf)); nrm=max(np.linalg.norm(D),1e-30)
    def res(p):
        A,w=p; g=np.sin(w*tf)/w-tf; mz=np.trapezoid(EZ*(A*g*g),tf,axis=1); r=(mz-D)/nrm; return np.r_[r.real,r.imag]
    best=None; mt=(m1+m2)/2
    for wg in np.linspace(0.6*mt,1.5*mt,7):
        s_=least_squares(res,[1.0,wg],bounds=([-np.inf,0.05],[np.inf,10]))
        if best is None or s_.cost<best.cost: best=s_
    wf=2*best.x[1]; res=np.sqrt(2*best.cost)
    print('      collect пары%s: ω=%.4f невязка=%.3f (цель %.3f)'%(' связана' if coupled else ' своб',wf,res,m1+m2),flush=True)
    return wf
def pair_collect_full(m1,m2,Tmax=4.0,vtx=None,nw=500,eps=0.05):
    """✗ ПОПЫТКА полного прибора (§719): одно-индексная резольвента P=Wf·(I−Kex·Wf)⁻¹ + collect + скан полюса ниже порога.
    НЕ ловит полюс связи (пик на нижней границе, B=1.0): истинная лестница P×P (два координата), обмен связывает координаты ДВУХ
    частиц; одно-индексное синхронное приближение недостаточно. Нужна полная P×P-лестница со структурой марша + stream-мир (точность лёгких масс = размер)."""
    vtx=m1*m2 if vtx is None else vtx
    G1=Gm(m1); G2=Gm(m2); Wf=G1*G2
    Kex=np.zeros((n,n)); Kex[L]=LS*16*np.pi*vtx*al*0.5*c/rho**2
    P=np.linalg.solve((np.eye(n)-Kex@Wf).T, Wf.T).T          # P = Wf·(I−Kex·Wf)⁻¹ (лестница)
    ii,jj=np.nonzero(Cb); T=X[ii,0]-X[jj,0]; ok=(T>1e-9)&(T<Tmax); Tt=T[ok]; w=P[ii,jj][ok]
    om=np.linspace(0.5*(m1+m2),0.999*(m1+m2),nw)             # ниже порога — полюс связи
    D=(w*np.exp(-eps*Tt)) @ np.exp(1j*np.outer(Tt,om)); S=np.abs(D); ip=int(np.argmax(S)); wb=float(om[ip])
    print('      полный collect: порог=%.3f полюс связи=%.4f B=%.4f (пик %d/%d, |D|=%.3g)'%(m1+m2,wb,(m1+m2)-wb,ip,nw,S[ip]),flush=True)
    return wb,(m1+m2)-wb
def pair_disp(m1,m2,coupled,K,u=(1,0,0),Tmax=4.0,vtx=None,blk=256):
    """Дисперсия пары при K≥1 (§721, механизм propagator31 на пару): плоско-волновой источник e^{iK·y/2} (импульс K центра масс),
    проекция отклика на cos(K·R), скан спектральной функции |D(ε−iω)| НИЖЕ порога континуума √(K²+(m1+m2)²) — пик = полюс связи.
    fit_tail (одиночный полюс) для пары ✗ (§721: континуум+полюс, не одиночный полюс); скан пика читает изолированный полюс связи."""
    vtx=m1*m2 if vtx is None else vtx; u=np.array(u,float); u=u/np.linalg.norm(u)
    G1=Gm(m1); G2T=Gm(m2).T.copy(); Vm=np.zeros((n,n),complex); vals=[]; tims=[]
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pblk=G1[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n),complex)
        for x1 in range(b0,b1):
            psi=Pblk[x1-b0]+(G1[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            band=np.nonzero(np.abs(t-t[x1])<Dl/2)[0]
            S=np.zeros(len(band),complex)
            if t[x1]<0.45: S+=np.exp(1j*K*(X[x1,1:]@u)/2)*np.where(t[band]<0.45,np.exp(1j*K*(X[band,1:]@u)/2),0)
            lk_=np.nonzero(L[x1,:]|L[:,x1])[0]
            Vm[x1,:]=S@G2T[band,:]
            if coupled: Vm[x1,:]+=(LS*16*np.pi*vtx*al*0.5*c/rho**2*psi[lk_])@G2T[lk_,:]
            Rx=(X[x1,1:][None,:]+X[band,1:])/2
            vals.append(psi[band]*np.cos(K*(Rx@u))); tims.append(0.5*(t[x1]+t[band]))
    vv=np.concatenate(vals); tt=np.concatenate(tims); dtb=0.5; nb=int(tt.max()/dtb)+1; kb=np.minimum((tt/dtb).astype(int),nb-1)
    Y=np.zeros(nb,complex); np.add.at(Y,kb,vv); tY=np.arange(nb)*dtb; ok=(tY>1.0)&(tY<Tmax)
    thr=math.sqrt(K*K+(m1+m2)**2); om=np.linspace(0.3*thr,0.999*thr,400); eps=0.05   # скан НИЖЕ порога континуума — полюс связи
    D=(Y[ok]*np.exp(-eps*tY[ok])) @ np.exp(1j*np.outer(tY[ok],om)); S=np.abs(D); ip=int(np.argmax(S)); w=float(om[ip])
    print('      дисперсия пары K=%.2f%s: ω=%.4f пик %d/400 |D|=%.3g (порог %.4f)'%(K,' связана' if coupled else ' своб',w,ip,S[ip],thr),flush=True)
    return w
def pair_vec(m1,m2,it=5):
    """векторная вершина (§17, энергозависимая 2E₁·2E₂ вместо 2m₁·2m₂): самосогласованно E_pair=частота связанной пары.
    Без внешнего поля — обмен светом по связям (чистый Фоккер). E1=m1/(m1+m2)·E_pair, E2=m2/(m1+m2)·E_pair; при E_pair=2m → ω≈m предел."""
    Ep=m1+m2; wp0=pair(m1,m2,False); wp1=wp0
    for _ in range(it):
        E1=m1/(m1+m2)*Ep; E2=m2/(m1+m2)*Ep
        wp1=pair(m1,m2,True,ref=wp0,vtx=E1*E2)
        if not np.isfinite(wp1): break
        if abs(wp1-Ep)<1e-4: Ep=wp1; break
        Ep=wp1
    return wp0,wp1
def helium(me,Z=2.0,ee=True,blk=256,ref=None):
    """Гелий ВЫРАЩЕННЫЙ из порядка (§723): 2 электрона + ядро Z, обмен светом. e–N связь — фаза на шагах электрона от поля ядра ИЗ СЧЁТА
    (тот же механизм что single/канон G1 «фаза на всех шагах», B_N=−2me·Z·U/ρ; поле U=nucleus+field_links — счёт событий ядра по связям);
    лестница e–N пересуммирована в одетый пропагатор G^N=(I−G_e·diag(B_N))⁻¹·G_e. e–e обмен (отталкивание, одноимённые) — ядро на связях со знаком −
    (λ_ee=16π·me²·α, то же ядро что pair). Полная лестница 2 электронов ψ=G^N·S·G^Nᵀ+G^N·K_ee·ψ·G^Nᵀ (марш P×P).
    ee=False → 2 независимых водородоподобных (сверка одевания с single). Чтение |ω| обе ветви, B_He=2me−ω_He."""
    import scipy.linalg as sl
    G=Gm(me); BN=-2*me*Z*UL/rho                                                        # e–N фаза от поля ядра (счёт), Z=2 гелий
    _ts=time.time(); GN=sl.solve_triangular(np.eye(n)-G*BN[None,:],G,lower=True); _tsolve=time.time()-_ts   # лестница e–N (trsm)
    G1=GN; G2T=GN.T.copy(); Vm=np.zeros((n,n),complex); vals=[]; dists=[]; tims=[]
    coeff_ee=-LS*16*np.pi*me*me*al*0.5*c/rho**2                                        # e–e отталкивание (−)
    _tm=time.time()
    for b0 in range(0,n,blk):
        b1=min(n,b0+blk); Pblk=G1[b0:b1,:b0]@Vm[:b0,:] if b0>0 else np.zeros((b1-b0,n),complex)
        for x1 in range(b0,b1):
            psi=Pblk[x1-b0]+(G1[x1,b0:x1]@Vm[b0:x1,:] if x1>b0 else 0)
            band=np.nonzero(np.abs(t-t[x1])<Dl/2)[0]
            r12=np.linalg.norm(X[band,1:]-X[x1,1:],axis=1)
            S=np.zeros(len(band),complex)
            if t[x1]<0.45: S+=np.exp(-al*me*r[x1])*np.where(t[band]<0.45,np.exp(-al*me*r[band]),0)
            lk_=np.nonzero(L[x1,:]|L[:,x1])[0]
            Vm[x1,:]=S@G2T[band,:]
            if ee: Vm[x1,:]+=(coeff_ee*psi[lk_])@G2T[lk_,:]
            vals.append(psi[band]); dists.append(r12); tims.append(0.5*(t[x1]+t[band]))
    _tmarch=time.time()-_tm
    if __import__('os').environ.get('HTIME','0')=='1': print('      [тайминг] solve e–N=%.2f с, марш P×P=%.2f с (N=%d)'%(_tsolve,_tmarch,n),flush=True)
    Y,dtb=chan(np.concatenate(vals),np.concatenate(dists),np.concatenate(tims))
    k0=int(1.5/dtb); om,ga,w=Hv.pencil(Y[:,k0:-1],dtb,10); target=2*me
    ok=(np.abs(om)>0.5*target)&(np.abs(om)<0.999*target)&(np.abs(ga)<0.5)               # связанные ниже порога 2me, |γ|<0.5
    tag='гелий 2e+ядро%s'%(' +e–e' if ee else ' без e–e')
    if ok.any():
        idx=np.nonzero(ok)[0]; j=idx[np.argmin(np.abs(om[idx]))]                        # ОСНОВНАЯ = наименьшая |ω| ниже порога
        print('      %s основная мода: ω=%+.3f γ=%+.2f (все: %s)'%(tag,om[j],ga[j],' '.join('%+.3f/%+.2f'%(o,g_) for o,g_ in zip(om,ga))),flush=True)
        return abs(om[j])
    print('      %s: связанных мод ниже порога нет'%tag,flush=True); return np.nan
out={}
for spec in (sys.argv[1:] or ['1.0:1.0']):
    if __import__('os').environ.get('DERIVED','0')=='1':
        kappa=float(__import__('os').environ.get('KAPPA','0.25')); k1,k2=(int(q) for q in spec.split(':'))
        tg=(1+5**0.5)/2; m1=math.sqrt(kappa*rho*tg**(-2*k1)); m2=math.sqrt(kappa*rho*tg**(-2*k2))   # лестница остановок §50 m_k=√(κρ_k)
    else:
        m1,m2=(float(q) for q in spec.split(':'))
    if __import__('os').environ.get('HELIUM','0')=='1':
        me,Z=m1,m2
        w0=helium(me,Z,False)                                # 2 электрона без e–e (основная мода ниже порога 2me)
        w1=helium(me,Z,True)                                 # с e–e отталкиванием
        B0=2*me-w0; B1=2*me-w1
        print('HELIUM α=%.2f me=%.3f Z=%.3f: без e–e B=%.4f (ω=%.4f); с e–e B_He=%.4f (ω=%.4f); e–e сдвиг=%.4f (отталкивание уменьшает связь ✓ если >0)   %.0f с'%(al,me,Z,B0,w0,B1,w1,B0-B1,time.time()-T0),flush=True)
        continue
    if __import__('os').environ.get('VVEC','0')=='1':
        mu=m1*m2/(m1+m2); ws0=single(mu,False); ws1=single(mu,True,ref=ws0)
        wp0,wp1=pair_vec(m1,m2)
        print('VVEC α=%.2f m1=%.3f m2=%.3f: B_μ=%.4f пара своб=%.4f связана=%.4f B=%.4f B_пары/B_μ=%.3f (векторная вершина §17)   %.0f с'%(al,m1,m2,ws0-ws1,wp0,wp1,wp0-wp1,(wp0-wp1)/(ws0-ws1),time.time()-T0),flush=True)
        continue
    if __import__('os').environ.get('DISP2','0')=='1':
        ks=[float(v) for v in __import__('os').environ.get('KS','1.0,1.5,2.0').split(',')]
        wf=np.array([pair_disp(m1,m2,False,K) for K in ks]); wc=np.array([pair_disp(m1,m2,True,K) for K in ks])
        Mf=math.sqrt(max(np.mean(wf**2-np.array(ks)**2),1e-9)); Mc=math.sqrt(max(np.mean(wc**2-np.array(ks)**2),1e-9))
        print('DISP2 α=%.2f m1=%.3f m2=%.3f: M_своб=%.4f (m1+m2=%.3f) M_связ=%.4f B=%.4f (дисперсия K≥1 §721)   %.0f с'%(al,m1,m2,Mf,m1+m2,Mc,(m1+m2)-Mc,time.time()-T0),flush=True)
        continue
    if __import__('os').environ.get('FULL','0')=='1':
        wb,B=pair_collect_full(m1,m2)
        print('FULL α=%.2f m1=%.3f m2=%.3f: полюс связи=%.4f B=%.4f (полный парный прибор §719)   %.0f с'%(al,m1,m2,wb,B,time.time()-T0),flush=True)
        continue
    if __import__('os').environ.get('DISP','0')=='1':
        w0=pair_collect(m1,m2,False); w1=pair_collect(m1,m2,True)
        print('DISP α=%.2f m1=%.3f m2=%.3f: своб=%.4f связана=%.4f B=%.4f (collect-прибор пары §718)   %.0f с'%(al,m1,m2,w0,w1,w0-w1,time.time()-T0),flush=True)
        continue
    mu=m1*m2/(m1+m2)
    ws0=single(mu,False); ws1=single(mu,True,ref=ws0); wp0=pair(m1,m2,False); wp1=pair(m1,m2,True,ref=wp0)
    out[spec]=(mu,ws0-ws1,wp0-wp1)
    print('α=%.2f, m1=%.3f, m2=%.3f, μ=%.3f: одна частица μ: B = %.4f (%.4f → %.4f); пара: B = %.4f (%.4f → %.4f); B_пары/B_μ = %.3f   %.0f с'%(al,m1,m2,mu,ws0-ws1,ws0,ws1,wp0-wp1,wp0,wp1,(wp0-wp1)/(ws0-ws1),time.time()-T0),flush=True)
