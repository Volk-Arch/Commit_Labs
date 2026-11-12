"""Кирпич спина: угол при ядре между двумя СРАВНИМЫМИ событиями y ≺ x — из порядка. Радар по цепочке ядра с часами из счёта:
T = (τ_p + τ_q)/2, D = (τ_q − τ_p)/2; τ²(y, x) — из счёта интервала; cos θ = (D_y² + D_x² − (T_x − T_y)² + τ²_yx)/(2 D_y D_x).
Все пары в формуле — сравнимые (событие и тики ядра, y и x). Сверка с координатами."""
import sys, math, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; T0=time.time(); H=float(sys.argv[1]) if len(sys.argv)>1 else 20.0; R=11.0
X=Af.make_world(1.0,H,R); X=X[np.argsort(X[:,0])]; N=len(X); ch=Ru.axis_chain(X)
tab=np.load('/home/claude/goldlab/goldlab/data/nv_table_gold31.npy')
def count(a,b):
    d1=X-X[a]; d2=X[b]-X
    return int(((d1[:,0]>0)&(d1[:,0]**2-(d1[:,1:]**2).sum(1)>1e-12)&(d2[:,0]>0)&(d2[:,0]**2-(d2[:,1:]**2).sum(1)>1e-12)).sum())
tau2=lambda n: math.sqrt(24*tab[min(n,len(tab)-1)]/math.pi)
clk=np.array([0.0]+[math.sqrt(tau2(count(ch[0],k))) for k in ch[1:]])
P,Q=Ru._radar(np.ascontiguousarray(X),ch); ok=(P>=0)&(Q>=0); idx=np.nonzero(ok)[0]
Tt=np.where(ok,(clk[P.astype(int)]+clk[Q.astype(int)])/2,np.nan); Dd=np.where(ok,(clk[Q.astype(int)]-clk[P.astype(int)])/2,np.nan)
r=np.linalg.norm(X[:,1:],axis=1); print('N=%d, тиков %d, радар у %.0f%% событий; D/r = %.3f ± %.3f  %.0f с'%(N,len(ch),100*ok.mean(),np.nanmedian(Dd[idx]/r[idx]),np.nanstd(Dd[idx]/r[idx]),time.time()-T0),flush=True)
rng=np.random.default_rng(2); res=[]
while len(res)<400:
    y=rng.choice(idx); x=rng.choice(idx)
    if X[x,0]<=X[y,0]: y,x=x,y
    d=X[x]-X[y]
    if not (d[0]>0 and d[0]**2-(d[1:]**2).sum()>1.0) or r[y]<1.5 or r[x]<1.5: continue
    c_o=(Dd[y]**2+Dd[x]**2-(Tt[x]-Tt[y])**2+tau2(count(y,x)))/(2*Dd[y]*Dd[x])
    c_t=(X[y,1:]@X[x,1:])/(r[y]*r[x]); res.append((c_t,c_o))
A=np.array(res); print('cos θ при ядре (пары y ≺ x, обе вне r < 1.5): ошибка %.3f ± %.3f, корреляция %.3f'%((A[:,1]-A[:,0]).mean(),(A[:,1]-A[:,0]).std(),np.corrcoef(A[:,0],A[:,1])[0,1]),flush=True)
