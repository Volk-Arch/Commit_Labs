import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; rho=float(sys.argv[1]); T0=time.time()
X=Af.make_world(rho,H,R); W=Ru.World(X,rho,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
print('ρ=%g N=%d, связей %.1f на событие, %.0f с'%(rho,N,len(W.lk)/N,time.time()-T0),flush=True)
Y,_=Af.shell_channels(W.at,W.run(np.zeros(N))); o,g,w=Hv.pencil(Y,0.5,8); print('  свободно:',' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(o,g,w) if 0.2<a<1.0 and cw>0.03*w[0]),' (непр. 0.466)',flush=True)
E=W.level(Un); print('  1s = %.4f (%+.1f%% к непрерывной 0.3079; при ρ=1 было +8.3%%)  %.0f с'%(E,100*(E/0.3079-1),time.time()-T0),flush=True)
