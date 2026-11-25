import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=1.0; M=0.7; R=float(sys.argv[1]); H=14.0; rho=float(sys.argv[2]) if len(sys.argv)>2 else 1.0; T0=time.time()
ref=Af.cont_level_hinv(M,R,H); print('M=0.7 a=1 R=%g ρ=%g: непрерывная (обрезка) %.4f'%(R,rho,ref),flush=True)
X=Af.make_world(rho,H,R); W=Ru.World(X,rho,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
print('  N=%d %.0f с'%(N,time.time()-T0),flush=True)
E=W.level(Un); print('  правила 1–4: 1s = %.4f (%+.1f%%)  %.0f с'%(E,100*(E/ref-1),time.time()-T0),flush=True)
