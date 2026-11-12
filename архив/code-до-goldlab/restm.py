import sys, numpy as np, math
sys.path.insert(0,'/home/claude/code'); sys.argv=sys.argv[:1]
import chiral as CH
from interact import Rule
w=CH.sym_world(4.0,24.0); X=w.X
KIND="действие"
for m0 in (0.0,):
  for mass in (0.5, 2.0, 5.0, 10.0, 20.0):
    W=Rule(X,m0,0.0,mass=mass,kind=KIND)
    s=[k for k in range(W.n) if abs(X[k,1])<1e-9 and -16<X[k,0]<-14][0]
    e0=[e for e in W.eout[s] if abs(W.rap[e])<1e-9][0]
    a,res=W.run(s,e0); t0=X[s,0]; spread=[]; inw=[]
    for dt in (2,4,8,12):
        t=t0+dt; cr=(X[W.I,0]<t)&(X[W.J,0]>=t)
        xm=X[W.I,1]+(X[W.J,1]-X[W.I,1])*(t-X[W.I,0])/(X[W.J,0]-X[W.I,0])
        p=np.abs(a[cr])**2; P=p.sum(); spread.append(math.sqrt((xm[cr]**2*p).sum()/P)/dt); inw.append(P)
    print(f'm0={m0} m={mass}: расплывание |x|/t при Δt 2/4/8/12: {" ".join(f"{v:.3f}" for v in spread)}; в мире {" ".join(f"{v:.2f}" for v in inw)}')
