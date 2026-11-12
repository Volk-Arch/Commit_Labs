import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time()
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
for k in [float(v) for v in sys.argv[1].split(',')]:
    W.kap=k; E=W.level(Un); print('κ=%.2f: 1s = %.4f (непрерывная 0.3079, S1 0.3027)  %.0f с'%(k,E,time.time()-T0),flush=True)
    if len(sys.argv)>2: Es=W.level(Un,pauli=1.0,E0=E)-E; print('κ=%.2f: спин %+.5f (непрерывная +0.0123)  %.0f с'%(k,Es,time.time()-T0),flush=True)
