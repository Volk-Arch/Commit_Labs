import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time(); seed=int(sys.argv[1]) if len(sys.argv)>1 else 1
X=Af.make_world(1.0,H,R,poisson_seed=seed); X=X[(X[:,0]>=0)&(X[:,0]<=H)]; W=Ru.World(X,1.0,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
print('посыпка seed=%d N=%d, связей %.1f на событие, %.0f с'%(seed,N,len(W.lk)/N,time.time()-T0),flush=True)
Y,_=Af.shell_channels(W.at,W.run(np.zeros(N))); o,g,w=Hv.pencil(Y,0.5,8); print('  свободно:',' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(o,g,w) if 0.2<a<1.0 and cw>0.03*w[0]),flush=True)
E=W.level(Un); print('  1s = %.4f (непр. 0.3079; кристалл 0.3336)  %.0f с'%(E,time.time()-T0),flush=True)
Es=W.level(Un,pauli=1.0,E0=E)-E; print('  спин %+.5f (непр. +0.0123; кристалл +0.0053)  %.0f с'%(Es,time.time()-T0),flush=True)
