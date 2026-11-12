"""«Улетевший свет»: нужно ли держать мир, куда ушла волна? Атом читается в шаре r < 7. Тот же канон (ядро-цепочка, поле по связям,
пинок по начальному срезу) на мирах R = 11, 9, 7.5; прибор один и тот же (слои до r = 7). Если уровень не меняется — мир можно резать по
нужной области: событиям вне прошлого области чтения нечего делать, а ушедшая волна назад не приходит."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; H=20.0; T0=time.time()
for R in (11.0,9.0,7.5):
    X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R).order_setup(Af.AL); N=len(W.X)
    W.at.R=7.0                                    # прибор: слои 0–7 на всех мирах
    U=W.U_order; lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
    E=Af._fixed_point(lambda e: lev(W.run(-(2*e*U-U*U),f=W.f_order)),0.85*M,tol=1e-4,it=8)
    rr=np.linalg.norm(W.X[:,1:],axis=1); t=W.X[:,0]; need=(rr<7+(H-t)).mean()
    print('R = %4.1f: событий %6d; 1s %.4f; в прошлом области чтения (r<7) — %.0f%% событий мира   %.0f с'%(R,N,E,100*need,time.time()-T0),flush=True)
