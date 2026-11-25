"""Ф7: спин из порядка через GPS по цепям (gps-doc). Мир H=40; атом живёт в под-мире «радарное время ядра ∈ [10, 30]» (срез одновременности
по часам ядра — понятие порядка). Каждое событие под-мира видят семь цепей-наблюдателей по прошлому и будущему большого мира:
r̂ — пересечение сфер (стоянки цепей тоже из радара), |∇U| — наклон поля из связей по радарному расстоянию до ядра. Сверка: координатные r̂ и ∇U."""
import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; T0=time.time(); sep=6.0
XB=Af.make_world(1.0,40.0,R); XB=XB[np.argsort(XB[:,0],kind='stable')]
anch=[(0,0,0),(sep,0,0),(0,sep,0),(0,0,sep),(-sep,0,0),(0,-sep,0),(0,0,-sep)]
chs=[Ru.axis_chain(XB)]+[Ru.observer_chain(XB,a,0.8) for a in anch[1:]]; clks=[Ru.chain_clock(XB,c) for c in chs]
Tn,P,res,ok,A=Ru.gps(XB,chs,clks); r0=Ru.radar_dist(XB,chs[0],clks[0])[1]
t0=np.nanmin(Tn); sub=np.isfinite(Tn)&(Tn>=t0+9)&(Tn<t0+29)            # под-мир: 20 единиц часов ядра
Xs=XB[sub].copy(); Xs[:,0]-=Xs[:,0].min(); o=np.argsort(Xs[:,0])
Ps=(P[sub]-A[0])[o]; oks=ok[sub][o]; r0s=r0[sub][o]
W=Ru.World(Xs,1.0,M,20.0,R).order_setup(Af.AL); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1)
Rm=Ru.procrustes_check(Ps[oks&(rr>1.5)&(rr<8)],W.X[oks&(rr>1.5)&(rr<8),1:])   # только для проверки
rh=Ps/np.maximum(np.linalg.norm(Ps,axis=1),1e-9)[:,None]; cs=((rh@Rm)*W.X[:,1:]).sum(1)/np.maximum(rr,1e-9)
mm=oks&(rr>1)&(rr<8)
print('N=%d (под-мир из %d); GPS у %.1f%% событий под-мира (в шаре r<8: %.1f%%); cos(r̂_GPS, r̂) медиана %.3f, доля >0.9 %.2f   %.0f с'%(N,len(XB),100*oks.mean(),100*oks[rr<8].mean(),np.median(cs[mm]),(cs[mm]>0.9).mean(),time.time()-T0),flush=True)
# |∇U| из порядка (среднее по слою — у одного события поле из связей дробовое, медиана = 0): профиль поля из связей по радарному расстоянию до ядра, наклон
U=W.U_order; g=np.isfinite(r0s); e=np.linspace(0,10,41); c=(e[1:]+e[:-1])/2
prof=np.array([np.mean(U[g&(r0s>=e[i])&(r0s<e[i+1])]) if (g&(r0s>=e[i])&(r0s<e[i+1])).sum()>20 else np.nan for i in range(40)])
q=np.isfinite(prof); dprof=np.gradient(np.interp(c,c[q],prof[q]),c); dprof=np.convolve(np.r_[dprof[0],dprof,dprof[-1]],np.ones(3)/3,'valid')
dU_o=np.where(g,np.interp(np.nan_to_num(r0s),c,np.maximum(dprof,0)),0.0)
print('|∇U| из порядка / аналитический (r 2–6): %.3f'%(np.median(dU_o[(rr>2)&(rr<6)&g])/np.median(W.at.dU[(rr>2)&(rr<6)&g])),flush=True)
SX=np.array([[0,1],[1,0]],complex); SY=np.array([[0,-1j],[1j,0]]); SZ=np.array([[1,0],[0,-1]],complex)
def sr_of(v): return v[:,0,None,None]*SX+v[:,1,None,None]*SY+v[:,2,None,None]*SZ
E=W.level_order(); print('уровень 1s (канон, без спина): %.4f   %.0f с'%(E,time.time()-T0),flush=True)
sr_c=W.at.sr.copy()
Es=W.level_order(pauli=1.0,E0=E)-E; print('спин: r̂, ∇U по координатам: %+.5f   %.0f с'%(Es,time.time()-T0),flush=True)
W.at.sr=sr_c*oks[:,None,None]
Es=W.level_order(pauli=1.0,E0=E,dU=dU_o)-E; print('спин: r̂ по координатам (та же маска), |∇U| из порядка: %+.5f   %.0f с'%(Es,time.time()-T0),flush=True)
W.at.sr=sr_of(np.where(oks[:,None],rh,0.0)@Rm)        # поворот кадра — калибровка; уровень от него не зависит (проверка ниже)
Es=W.level_order(pauli=1.0,E0=E,dU=dU_o)-E; print('спин из порядка: r̂ — GPS по 7 цепям, |∇U| — из порядка: %+.5f   %.0f с'%(Es,time.time()-T0),flush=True)
W.at.sr=sr_of(np.where(oks[:,None],rh,0.0))
Es=W.level_order(pauli=1.0,E0=E,dU=dU_o)-E; print('то же в собственном кадре цепей (без поворота): %+.5f   %.0f с'%(Es,time.time()-T0),flush=True)
print('для сравнения: непрерывный +0.0123; координатный при ρ=1 (§36) +0.0053',flush=True)
