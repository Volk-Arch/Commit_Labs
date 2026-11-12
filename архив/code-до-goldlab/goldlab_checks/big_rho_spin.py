import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; rho=float(sys.argv[1]); E=float(sys.argv[2]); T0=time.time()
X=Af.make_world(rho,H,R); W=Ru.World(X,rho,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
Es=W.level(Un,pauli=1.0,E0=E)-E; print('ρ=%g: спин %+.5f (непр. +0.0123; при ρ=1 было +0.0053)  %.0f с'%(rho,Es,time.time()-T0),flush=True)
