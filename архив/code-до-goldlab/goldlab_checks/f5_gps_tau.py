"""Ф5: τ внутренних пар без счёта каждого интервала — из эмерджентных координат (GPS по семи цепям-наблюдателям; часы цепей — счёт).
Сравнимость пар и связи — сам порядок. Масштаб GPS калибруется счётом на выборке глубоких пар (одно число). Сверка: уровень 1s с τ кристалла."""
import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
W,obs=Ru.observed_world(M); X=W.X; N=len(X); rr=np.linalg.norm(X[:,1:],axis=1); ok=obs['ok']
Rm=Ru.procrustes_check(obs['P'][ok&(rr>1.5)&(rr<8)],X[ok&(rr>1.5)&(rr<8),1:])
err=np.linalg.norm(obs['P']@Rm-X[:,1:],axis=1)
print('N=%d (большой мир %d); GPS (≥4 цепей) у %.1f%% событий; ошибка положения медиана %.2f (r<8) / %.2f (все)   %.0f с'%(N,obs['nbig'],100*ok.mean(),np.nanmedian(err[ok&(rr<8)]),np.nanmedian(err[ok]),time.time()-T0),flush=True)
tab=np.load('/home/claude/goldlab/goldlab/data/nv_table_gold31.npy'); G=np.c_[obs['T'],obs['P']@Rm]
rng=np.random.default_rng(5); idx=np.nonzero(ok)[0]; pr=[]
while len(pr)<600:
    i,j=rng.choice(idx,2)
    if X[i,0]>X[j,0]: i,j=j,i
    e=X[j]-X[i]
    if not(e[0]>3 and e[0]**2-(e[1:]**2).sum()>9): continue
    a=X-X[i]; b=X[j]-X
    n=int(((a[:,0]>0)&(a[:,0]**2-(a[:,1:]**2).sum(1)>1e-12)&(b[:,0]>0)&(b[:,0]**2-(b[:,1:]**2).sum(1)>1e-12)).sum())
    if n<200: continue
    g=G[j]-G[i]; pr.append(((24*Ru.nv_of(n,tab)/math.pi)**0.25, math.sqrt(max(g[0]**2-(g[1:]**2).sum(),0))))
pr=np.array(pr); k=np.median(pr[:,0]/pr[:,1]); print('калибровка счётом (600 глубоких пар): τ_счёт/τ_GPS = %.4f (16–84%%: %.3f–%.3f)'%(k,*np.percentile(pr[:,0]/pr[:,1],[16,84])),flush=True)
Gk=G*k; miss=~ok; Gk[miss]=X[miss]         # где GPS нет — координаты кристалла (доля указана)
print('без GPS %.1f%% событий (у края цилиндра) — для них τ по кристаллу'%(100*miss.mean()),flush=True)
U=W.U_order; lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
E_c=Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),f=W.f_order)),0.85*M,tol=3e-4); print('1s, τ по кристаллу: %.4f   %.0f с'%(E_c,time.time()-T0),flush=True)
E_g=Af._fixed_point(lambda E: lev(Ru.run_gps(W,Gk,-(2*E*U-U*U))),E_c,tol=3e-4); print('1s, τ из GPS-координат (порядок): %.4f   %.0f с'%(E_g,time.time()-T0),flush=True)
E_r=Af._fixed_point(lambda E: Ru.level_radar(W,Ru.run_gps(W,Gk,-(2*E*U-U*U)),obs),E_g,tol=3e-4); print('то же, прибор — радар ядра: %.4f   %.0f с'%(E_r,time.time()-T0),flush=True)
print('для сравнения: непрерывная 0.3079',flush=True)
