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
LS=float(__import__('os').environ.get('LS','1.0')); rho=float(__import__('os').environ.get('RHO','1.0')); al=float(__import__('os').environ.get('ALPHA','0.8')); a=0.5; H=float(__import__('os').environ.get('HH','12.0')); R=float(__import__('os').environ.get('RR','5.0')); Dl=0.4; T0=time.time()
from goldlab.world import rules31 as R31
_X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X
EW=R31.ExchangeWorld(_X,rho,al,LS=LS,Dl=Dl,TAU_COUNT=__import__('os').environ.get('TAU_COUNT','0')=='1',FIELD=__import__('os').environ.get('FIELD','links'),LAMG=float(__import__('os').environ.get('LAMG','0.75')))   # ЕДИНЫЙ движок (§727)
n=EW.n; t=EW.t; r=EW.r; X=EW.X; c=EW.c; UL=EW.UL; Gm=EW.Gm   # диагностики ниже берут порядок временно (§734: EW.Cb/L/TAU не хранятся)
_ft='счёт (count_field31)' if __import__('os').environ.get('FIELD','links')=='count' else 'связи (field_links ∝1/√ρ)'
print('N=%d; поле ядра [%s] у r∈[2,3]: U·r = %.3f (α = %.2f)   %.0f с'%(n,_ft,np.mean((UL*r)[(r>2)&(r<3)&(t>4)]),al,time.time()-T0),flush=True)
def read(Y,dtb,target,tag,lo=0.7,hi=2.0): return EW.read(Y,dtb,target,tag,lo,hi)
def chan(vals,dist,tim,nsh=5,Rmax=5.0,dtb=float(__import__("os").environ.get("DTB","0.5"))): return EW.chan(vals,dist,tim,nsh,Rmax,dtb)
def single(m,coupled,ref=None): return EW.single(m,coupled,ref)
def pair(m1,m2,coupled,kap=1j,blk=256,ref=None,vtx=None,raw=False): return EW.pair(m1,m2,coupled,kap,blk,ref,vtx,raw)
def pair_collect(m1,m2,coupled=False,Tmax=4.0,vtx=None):
    """Collect-сумма ВЕСОВ пропагатора пары (§718, принцип propagator31.collect верен): D(z)=Σ_{y≺x} w[x,y]·e^{−zΔt}, w=G1·G2 (покой K=0).
    ◐ ЧАСТИЧНО: полюсный фит свободной пары ✗ — свободная пара при K=0 есть ПОРОГ/разрез от m1+m2, не изолированный полюс
    (fit_tail ω=0, парная модель g² ω=4.88 vs 2.0). Читать надо полюс СВЯЗАННОЙ пары ниже порога ПОЛНОЙ обменной лестницей (не одно звено)."""
    from goldlab.instruments.dispersion import zgrid
    from scipy.optimize import least_squares
    vtx=m1*m2 if vtx is None else vtx
    Cb, L, TAU = EW._dense_order(); G1=EW._Gm_from(m1,Cb,L,TAU); G2=EW._Gm_from(m2,Cb,L,TAU); ii,jj=np.nonzero(Cb); T=X[ii,0]-X[jj,0]; ok=(T>1e-9)&(T<Tmax)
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
    Cb, L, TAU = EW._dense_order(); G1=EW._Gm_from(m1,Cb,L,TAU); G2=EW._Gm_from(m2,Cb,L,TAU); Wf=G1*G2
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
    Cb, L, TAU = EW._dense_order(); G1=EW._Gm_from(m1,Cb,L,TAU); G2T=EW._Gm_from(m2,Cb,L,TAU).T.copy(); Vm=np.zeros((n,n),complex); vals=[]; tims=[]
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
    """Гелий выращенный — вызов ЕДИНОГО движка rules31.ExchangeWorld.helium (§727). e–N фаза из счёта + e–e обмен (−)."""
    return EW.helium(me,Z,ee,blk,ref,htime=__import__('os').environ.get('HTIME','0')=='1')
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
    if __import__('os').environ.get('LITHIUM','0')=='1':
        me,Z=m1,m2
        w0=EW.lithium(me,Z,False,htime=__import__('os').environ.get('HTIME','0')=='1')
        B0=3*me-w0
        if __import__('os').environ.get('LIEE','1')=='1':
            w1=EW.lithium(me,Z,True,htime=__import__('os').environ.get('HTIME','0')=='1'); B1=3*me-w1
            print('LITHIUM α=%.2f me=%.3f Z=%.3f: без e–e B=%.4f (ω=%.4f); с e–e B_Li=%.4f (ω=%.4f); e–e сдвиг=%.4f   %.0f с'%(al,me,Z,B0,w0,B1,w1,B0-B1,time.time()-T0),flush=True)
        else:
            print('LITHIUM α=%.2f me=%.3f Z=%.3f: без e–e B=%.4f (ω=%.4f)   %.0f с'%(al,me,Z,B0,w0,time.time()-T0),flush=True)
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
