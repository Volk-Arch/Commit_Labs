import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time()
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
print('N=%d %.0f с'%(N,time.time()-T0),flush=True)
for knb,s0 in [tuple(float(v) for v in a.split(':')) for a in sys.argv[1].split(',')]:
    W.knb=knb; W.s0=s0
    Y,_=Af.shell_channels(W.at,W.run(np.zeros(N))); o,g,w=Hv.pencil(Y,0.5,8)
    fr=' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(o,g,w) if a>0.2 and a<1.0 and cw>0.03*w[0])
    E=W.level(Un); print('κ_сосед=%.2f s0=%.1f: свободно %s; 1s = %.4f (непр. 0.3079)  %.0f с'%(knb,s0,fr,E,time.time()-T0),flush=True)
    if len(sys.argv)>2: Es=W.level(Un,pauli=1.0,E0=E)-E; print('   спин %+.5f (непр. +0.0123)  %.0f с'%(Es,time.time()-T0),flush=True)
