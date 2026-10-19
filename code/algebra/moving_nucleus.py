"""Ф8, первый шаг: ядро движется. Энергия — частота по часам наблюдателя (цепочки ядра); значит, уровень атома с движущимся ядром, прочитанный
по его собственным часам и радару, обязан совпасть с уровнем при покое (Лоренц; кристалл буст-инвариантен). Поле — фаза на шагах по часам ядра
(без E): A = U′·u, фаза шага = Ū′·(u·Δx); U′ — мягкий Кулон в рамке ядра (проверка механизма — поле формулой). Прибор — радар движущейся цепочки ядра
(слои по радарному расстоянию, отсчёты по её часам) — он сам едет с ядром. Для сравнения — частота по лабораторному времени (ожидание E/γ)."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=0.5; M=0.618; H=20.0; R=8.5; T0=time.time()
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R).order_setup(0.6); X=W.X; t=X[:,0]; n=len(X)
print('N=%d   %.0f с'%(n,time.time()-T0),flush=True)
def moving_chain(X,x0,v,r_t=0.5):
    d=np.sqrt((X[:,1]-(x0+v*X[:,0]))**2+X[:,2]**2+X[:,3]**2); idx=np.nonzero(d<r_t)[0]; idx=idx[np.argsort(X[idx,0])]; keep=[idx[0]]
    for i in idx[1:]:
        e=X[i]-X[keep[-1]]
        if e[0]>0 and e[0]**2-(e[1:]**2).sum()>1e-12: keep.append(i)
    return np.array(keep)
for v in (0.0,0.25,0.447):
    g=1/math.sqrt(1-v*v); x0=-v*H/2
    par=g*(X[:,1]-x0-v*t); rp=np.sqrt(par**2+X[:,2]**2+X[:,3]**2); U=-Af.AL/np.sqrt(rp**2+Af.A**2); Tn=g*(t-v*X[:,1])      # рамка ядра
    f=np.zeros((n,2),complex); f[:,0]=np.where(t<0.45,np.exp(-Af.AL*M*np.sqrt((X[:,1]-x0)**2+X[:,2]**2+X[:,3]**2)),0)
    phi=np.conj(Ru.run_phase(W,U,Tn,f=f))
    ch=moving_chain(X,x0,v); clk=Ru.chain_clock(X,ch); Tr,D,ok=Ru.radar_dist(X,ch,clk)
    Y,dtb=Ru.radar_channels(phi,Tr-np.nanmin(Tr),D,np.nanmax(Tr)-np.nanmin(Tr),6.0); om,ga,w=Hv.pencil(Y,dtb,8); k=(om>0.05)&(om<M)&(np.abs(ga)<0.12)
    E_own=om[np.nonzero(k)[0][0]] if k.any() else np.nan
    # лабораторное время: слои по расстоянию до ядра в лаб. рамке
    dl=np.sqrt((X[:,1]-x0-v*t)**2+X[:,2]**2+X[:,3]**2); Y2,dt2=Ru.radar_channels(phi,t,dl,H,6.0); om2,ga2,w2=Hv.pencil(Y2,dt2,8); k2=(om2>0.05)&(om2<M)&(np.abs(ga2)<0.12)
    E_lab=om2[np.nonzero(k2)[0][0]] if k2.any() else np.nan
    print('v = %.3f (γ = %.3f): тиков у цепочки ядра %d, часы/собств. время %.3f; уровень по часам ядра (радар) %.4f; по лаб. времени %.4f (ожидание E/γ = %.4f)   %.0f с'%(v,g,len(ch),clk[-1]/((X[ch[-1],0]-X[ch[0],0])/g),E_own,E_lab,E_own/g if np.isfinite(E_own) else np.nan,time.time()-T0),flush=True)
