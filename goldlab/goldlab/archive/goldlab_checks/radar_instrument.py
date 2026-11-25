"""Ф3: прибор из порядка на длинном мире. Тот же атом (канон), уровень читается двумя приборами: координатные шаровые слои (как раньше)
и радар по цепочке ядра (слои по радарному расстоянию, отсчёты по часам ядра из счёта, отсчёт — сумма φ по событиям)."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
W,obs=Ru.observed_world(M); rr=np.linalg.norm(W.X[:,1:],axis=1)
g=np.isfinite(obs['T'])
print('N=%d; радар ядра у %.1f%% событий; часы ядра/время corr %.4f, D/r (1<r<8) медиана %.3f   %.0f с'%(len(W.X),100*np.isfinite(obs['D']).mean(),np.corrcoef(obs['T'][g],W.X[g,0])[0,1],np.nanmedian((obs['D']/rr)[(rr>1)&(rr<8)]),time.time()-T0),flush=True)
U=W.U_order
for name,lev in (('координатные слои',lambda p: Af.level_hinv(W.at,p)),('радар ядра (из порядка)',lambda p: Ru.level_radar(W,p,obs))):
    E=Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),f=W.f_order)),0.85*M,tol=3e-4)
    print('1s, прибор — %s: %.4f   %.0f с'%(name,E,time.time()-T0),flush=True)
phi0=W.run(np.zeros(len(W.X)),f=W.f_order)
print('свободно: координатные слои %.4f, радар %.4f (непр. 0.466)'%(Af.level_hinv(W.at,phi0),Ru.level_radar(W,phi0,obs)),flush=True)
print('для сравнения: 1s непрерывная 0.3079; канон H=20 0.3247',flush=True)
# --- к Ф7: масштабирование спинового сдвига (член Паули во втором порядке → ∝ pauli²) ---
E=W.level_order()
for pl in (1.0,2.0):
    print('спин (координаты), pauli=%.0f: %+.5f   %.0f с'%(pl,W.level_order(pauli=pl,E0=E)-E,time.time()-T0),flush=True)
# --- к Ф5: τ² из GPS-координат (следствие порядка) против τ из счёта, на случайных сравнимых парах ---
import math
tab=np.load('/home/claude/goldlab/goldlab/data/nv_table_gold31.npy'); X=W.X; ok=obs['ok']; Pg=obs['P']; Tg=obs['T']
rng=np.random.default_rng(3); idx=np.nonzero(ok&(rr<8))[0]; out=[]
while len(out)<2000:
    i,j=rng.choice(idx,2)
    if X[i,0]>X[j,0]: i,j=j,i
    e=X[j]-X[i]
    if not(e[0]>0 and e[0]**2-(e[1:]**2).sum()>1e-12): continue
    a=X-X[i]; b=X[j]-X
    n=int(((a[:,0]>0)&(a[:,0]**2-(a[:,1:]**2).sum(1)>1e-12)&(b[:,0]>0)&(b[:,0]**2-(b[:,1:]**2).sum(1)>1e-12)).sum())
    out.append(((Tg[j]-Tg[i])**2-((Pg[j]-Pg[i])**2).sum(),n))
o=np.array(out); tc=(24*np.array([Ru.nv_of(int(k),tab) for k in o[:,1]])/math.pi)**0.25; tg=np.sqrt(np.maximum(o[:,0],0))
for lo,hi in ((0,10),(10,100),(100,1000),(1000,1e9)):
    m=(o[:,1]>=lo)&(o[:,1]<hi)
    if m.sum()>10: print('Ф5: n∈[%g,%g) пар %d: τ_GPS/τ_счёт медиана %.3f (16–84%%: %.3f–%.3f), τ²_GPS<0 у %.0f%%'%(lo,hi,m.sum(),np.median(tg[m]/tc[m]),*np.percentile(tg[m]/tc[m],[16,84]),100*(o[m,0]<0).mean()),flush=True)
