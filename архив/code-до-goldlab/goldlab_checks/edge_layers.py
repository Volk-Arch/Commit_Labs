"""Недобор связей на малых dt: плотность пар по слоям n (0 — связи) по времени разделения, кристалл-ромб. Подбор положительных весов слоёв
так, чтобы накопленная плотность края c·Σ w_n A_n совпадала с точным t²/2 (нормировка света и нулевой недобор)."""
import sys, math, numpy as np
from scipy.optimize import nnls
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import worlds as Wd, ordercone as Oc
H=float(sys.argv[1]) if len(sys.argv)>1 else 19.0; K=8
X=Wd.gold31(1.0,'diamond',H=H).X
if len(sys.argv)>2:
    rng=np.random.default_rng(int(sys.argv[2])); P=rng.uniform(-H/2,H/2,(rng.poisson(H**4),4)); X=P[np.abs(P[:,0])+np.linalg.norm(P[:,1:],axis=1)<=H/2]
X=X[np.argsort(X[:,0])]; N=len(X); U,C,Cnt=Oc.causal(X); t=X[:,0]; r=np.linalg.norm(X[:,1:],axis=1)
c=1/(2*math.pi*math.sqrt(6)); hh=H/2
tg=np.nonzero((t>hh-7)&(t<hh-5)&(r<1.5))[0]     # цели: их прошлое внутри ромба до dt ≈ (H − 1)/2
Tm=(hh+(hh-6))/2-1.5; db=0.25; bins=np.arange(0,Tm+db,db); A=np.zeros((K+1,len(bins)-1))
for x in tg:
    ys=np.nonzero(C[:,x]&(Cnt[:,x]<=K))[0]; A+=np.array([np.histogram(t[x]-t[ys[Cnt[ys,x]==n]],bins)[0] for n in range(K+1)])
A/=len(tg); tc=0.5*(bins[1:]+bins[:-1]); F=np.cumsum(A,axis=1)   # накопленное число пар слоя n до dt
print('N=%d целей %d, окно dt ≤ %.1f'%(N,len(tg),Tm))
T=bins[1:]; tgt=T*T/2
print('только связи: накоплено c·Σ / (T²/2) при T=2,3,4,6,8:',' '.join('%.3f'%(c*F[0,np.argmin(abs(T-x))]/(x*x/2)) for x in (2,3,4,6,8) if x<=Tm))
print('недобор связей (T²/2 − c·F0) при T=3,4,6,8:',' '.join('%.2f'%(x*x/2-c*F[0,np.argmin(abs(T-x))]) for x in (3,4,6,8) if x<=Tm))
sel=T>=1.0
for Kf in (0,1,2,3,4,6,8):
    w,res=nnls((c*F[:Kf+1,sel]).T,tgt[sel]); fit=c*(w@F[:Kf+1])
    print('слои 0..%d: веса %s  ошибка накопленного при T=2,3,4,6,8: %s'%(Kf,np.round(w,3),' '.join('%+.2f'%(fit[np.argmin(abs(T-x))]-x*x/2) for x in (2,3,4,6,8) if x<=Tm)))
np.savez('/home/claude/code/goldlab_checks/edge_layers.npz',A=A,T=T,tc=tc)
