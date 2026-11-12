import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru, hinv as Hv
Af.AL=0.6; M=1/((1+5**0.5)/2)**2; R=11.0; H=20.0; T0=time.time(); ref=0.3026
X=Af.make_world(1.0,H,R); W=Ru.World(X,1.0,M,H,R); N=len(W.X)
g,nuc=Ru.nucleus(W.X,1.0); UL=W.field_links(g,Af.AL); f=np.zeros(N,complex); f[np.diff(W.ptr)==0]=1.0
for order,tm in ((2,2.5),(2,3.5),(1,1.6)):
    phi=Ru.run_dyn(W,UL,f=f,tmax=tm,order=order); Y,dtb=Af.shell_channels(W.at,phi); om,ga,w=Hv.pencil(Y,dtb,10)
    k=(np.abs(om)>0.05)&(np.abs(om)<M)&(np.abs(ga)<0.15); E6=abs(om[np.nonzero(k)[0][0]]) if k.any() else np.nan
    print('[Ф6] трафарет порядка %d, dt < %.1f: 1s = %.4f (%+.1f%%; вставка при E 0.3247)  моды %s  %.0f с'%(order,tm,E6,100*(E6/ref-1),' '.join('%.3f/%+.3f'%(a,b) for a,b,cw in zip(om,ga,w) if cw>0.05*w[0])[:70],time.time()-T0),flush=True)
