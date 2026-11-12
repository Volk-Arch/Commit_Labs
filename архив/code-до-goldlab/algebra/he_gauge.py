"""ПРОВЕРКА КАЛИБРОВКИ (без подгонок): вершина «через энергию минус потенциал» 2(E − U) — это фаза на шагах, записанная на одной частоте.
Если это так, то сдвиг всего потенциала на постоянную δU обязан сдвинуть уровень ровно на δU (калибровочная инвариантность: постоянная фаза e^{−iδU·t}
на каждом шаге — это просто другие часы). Если сдвиг Z·δU с Z ≠ 1 — вставка «весит» электрон неправильно, и тот же Z входит в вершину пары.
Мир и электрон — как в he_pole.py (Z = 2, α_e = 0.4). Только векторные треугольные решения (дёшево)."""
import sys, math, time, os, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, rules31 as Ru, observe as Ob, hinv as Hv
from scipy.special import j1
from scipy.linalg import solve_triangular
rho=1.0; ae=float(os.environ.get('AE','0.4')); Z=2.0; m=1.0; H=float(os.environ.get('HW','18.0')); R=5.0; T0=time.time(); c=math.sqrt(rho)/(2*math.pi*math.sqrt(6))
X=Wd.gold31(rho,'cylinder',H=H,Rc=R,Rs=50.0).X; X=np.ascontiguousarray(X[np.argsort(X[:,0],kind='stable')]); n=len(X); t=X[:,0]-X[:,0].min(); r=np.linalg.norm(X[:,1:],axis=1)
G=np.zeros((n,n)); L=np.zeros((n,n),bool)
Cb=np.zeros((n,n),bool)
for i0 in range(0,n,1000):
    d=X[i0:i0+1000,None,:]-X[None,:,:]; u=d[...,0]**2-(d[...,1:]**2).sum(-1); cb=(d[...,0]>0)&(u>1e-12); Cb[i0:i0+1000]=cb
    tau=np.sqrt(np.maximum(u,1e-24)); G[i0:i0+1000]=np.where(cb,-m*j1(m*tau)/(4*np.pi*tau),0.0)
Cf=Cb.astype(np.float32); L=Cb&((Cf@Cf)==0); del Cf, Cb
G[L]+=c
Wl=Ru.World(X,rho,m,H,R); g,_=Ru.nucleus(Wl.X,1.0); same=np.allclose(Wl.X,X); o=np.argsort(X[:,0]); io=np.argsort(o)
UW=Wl.field_links(g,Z*ae); U=UW if same else UW[io]
minimal=~(L.any(axis=1)); kp=Z*ae*m; f=np.where(minimal,np.exp(-kp*r),0.0)
Gf=G@f
print('N=%d   %.0f с'%(n,time.time()-T0),flush=True)
sel=(t>2.0)&(t<H-1.0)&(r<4.5); om=np.linspace(0.3,1.4,2201)
sh=np.linspace(0,4.5,7); kk=np.digitize(r,sh)-1; ed=np.arange(2.0,H-1.0+1e-9,0.25)
def phi_of(E,Uv):
    A=np.eye(n)-G*(-(2*E*Uv-Uv*Uv)/rho)[None,:]
    return solve_triangular(A,Gf,lower=True,unit_diagonal=True,check_finite=False)
def lev_spec(phi):
    S=Ob.spectrum(t[sel],np.exp(-kp*r[sel])*phi[sel],om); pk=Ob.peaks(om,S/S.max(),0.05); return max(pk,key=lambda z:z[1])[0] if pk else np.nan
def lev_hinv(phi):
    Y=[]
    for k in range(len(sh)-1):
        s_=sel&(kk==k); kb=np.digitize(t[s_],ed)-1; ok=(kb>=0)&(kb<len(ed)-1)
        cnt=np.bincount(kb[ok],minlength=len(ed)-1); y=np.bincount(kb[ok],phi[s_][ok],len(ed)-1)/np.maximum(cnt,1); Y.append(y)
    Y=np.array(Y)*np.exp(1j*0)            # вещественный пинок: ветви ±ω вместе
    om_,ga_,w_=Hv.pencil(Y,0.25,10); msk=(om_>0.5)&(om_<1.0)
    if not msk.any(): msk=np.abs(om_)>0.5
    i=np.nonzero(msk)[0][0]; return abs(om_[i])
def fixed(Uv,E=0.9,rd=lev_hinv):
    # секущая по F(E) = ω(E) − E
    E1=E; w1=rd(phi_of(E1,Uv)); E2=w1; w2=rd(phi_of(E2,Uv))
    for it in range(8):
        F1=w1-E1; F2=w2-E2
        if abs(F2)<1e-5 or F2==F1: break
        E3=E2-F2*(E2-E1)/(F2-F1); E1,w1=E2,w2; E2=E3; w2=rd(phi_of(E2,Uv))
    return E2, w2
E0,_=fixed(U); E0s,_=fixed(U,rd=lev_spec)
print('один электрон: неподвижная точка E0 = %.5f (гармоническая инверсия), %.5f (пик спектра)   %.0f с'%(E0,E0s,time.time()-T0),flush=True)
print('наклон ω(E) у неподвижной точки:',flush=True)
for dE in (-0.05,0.05):
    print('   E = %.4f → ω = %.5f'%(E0+dE,lev_hinv(phi_of(E0+dE,U))),flush=True)
print('КАЛИБРОВКА: U → U + δU (постоянная). Ожидание: E(δU) − E0 = δU ровно.',flush=True)
res=[]
for dU in (-0.04,-0.02,0.02,0.04):
    Ed,_=fixed(U+dU,E=E0+dU); res.append((dU,Ed-E0)); print('   δU = %+.3f: сдвиг уровня %+.5f, отношение %.4f   %.0f с'%(dU,Ed-E0,(Ed-E0)/dU,time.time()-T0),flush=True)
Zw=np.polyfit([a for a,b in res],[b for a,b in res],1)[0]
print('ИТОГ калибровки: dE/dδU = %.4f (обязано быть 1)'%Zw,flush=True)
# то же для «частоты без вставки»: ω при фиксированной E вставки (смысл: насколько ω следит за U сама, без неподвижной точки)
w_a=lev_hinv(phi_of(E0,U+0.02)); w_b=lev_hinv(phi_of(E0,U-0.02)); print('   при неподвижной E вставки: dω/dδU = %.4f'%((w_a-w_b)/0.04),flush=True)
np.save('/home/claude/code/algebra/he_gauge_res.npy',np.array([E0,E0s,Zw]))
