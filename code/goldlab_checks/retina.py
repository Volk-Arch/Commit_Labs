"""Сетчатка: густо только у ядра (r < r1), веса знают местную плотность. Лёгкий атом m = 1/τ², α = 0.6, a = 0.5, R = 11, H = 20.
Сравнение: однородно ρ = 1 — 1s +8.3 %, спин 43 %; однородно ρ = 2 — +4.4 %, 71 %; непрерывная 0.3079 / +0.0123."""
import sys, time, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0
for arg in sys.argv[1].split(','):
    r1,rin=map(float,arg.split(':')); T0=time.time()
    X,rev=Ru.retina_world(H,R,r1,rin); W=Ru.World(X,1.0,M,H,R,rho_ev=rev); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
    print('сетчатка r1=%g ρ_внутри=%g: событий %d (плотных %d), %.0f с'%(r1,rin,N,(W.rev>1).sum(),time.time()-T0),flush=True)
    Y,_=Af.shell_channels(W.at,W.run(np.zeros(N))); o,g,w=Hv.pencil(Y,0.5,8); print('  свободно:',' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(o,g,w) if 0.2<a<1.0 and cw>0.03*w[0]),' (непр. 0.466)',flush=True)
    E=W.level(Un); print('  1s = %.4f (%+.1f%%)  %.0f с'%(E,100*(E/0.3079-1),time.time()-T0),flush=True)
    if len(sys.argv)>2: Es=W.level(Un,pauli=1.0,E0=E)-E; print('  спин %+.5f (%.0f%%)  %.0f с'%(Es,100*Es/0.01226,time.time()-T0),flush=True)
