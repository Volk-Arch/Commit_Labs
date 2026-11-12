import sys, time, math, json, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=float(sys.argv[1]); M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time()
ref=Af.cont_level_hinv(M,R,H); refs=Af.cont_level_hinv(M,R,H,pauli=1.0)-ref; print('a=%.2f непрерывная: 1s %.4f, спин %+.5f'%(Af.A,ref,refs),flush=True)
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X); rr=np.linalg.norm(W.X[:,1:],axis=1); Un=-Af.AL/np.sqrt(rr**2+Af.A**2)
E=W.level(Un); print('a=%.2f правила 1–4: 1s = %.4f (%+.1f%%)  %.0f с'%(Af.A,E,100*(E/ref-1),time.time()-T0),flush=True)
Es=W.level(Un,pauli=1.0,E0=E)-E; print('a=%.2f спин %+.5f (%.0f%%)  %.0f с'%(Af.A,Es,100*Es/refs,time.time()-T0),flush=True)
# правило 5: поле ядра из связей, заряд нормирован счётом событий источника (Σ g по событиям за единицу времени = 1)
g=3*Af.A**2/(4*math.pi)*(rr**2+Af.A**2)**-2.5; t=W.X[:,0]; q=g[(t>2)&(t<H-2)].sum()/(H-4); g=g/q
UL=W.field_links(g,Af.AL); late=t>8
print('  поле из связей / аналитическое:',' '.join('r∈[%g,%g): %.3f'%(a,b,np.mean(UL[late&(rr>=a)&(rr<b)]/Un[late&(rr>=a)&(rr<b)])) for a,b in ((0,1),(1,2),(2,4),(4,7),(7,10))),flush=True)
E5=W.level(UL); print('a=%.2f правила 1–5 (поле из связей): 1s = %.4f (%+.1f%%)  %.0f с'%(Af.A,E5,100*(E5/ref-1),time.time()-T0),flush=True)
