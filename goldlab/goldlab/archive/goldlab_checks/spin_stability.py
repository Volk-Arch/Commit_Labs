"""Ф7, разбор: почему спиновый сдвиг 1s скачет от мира к миру (0.002–0.018)? Квадратичность по Паули и зависимость от прибора и мира."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
from goldlab import atom31f as Af, rules31 as Ru
Af.AL=0.6; Af.A=0.5; M=1/((1+5**0.5)/2)**2; T0=time.time()
for R in (7.5,11.0):
    X=Af.make_world(1.0,20.0,R); W=Ru.World(X,1.0,M,20.0,R).order_setup(0.6); U=W.U_order
    for Rread in ((6.0,7.5) if R<10 else (7.5,11.0)):
        W.at.R=Rread; lev=lambda phi: Af.level_hinv(W.at,phi) if np.all(np.isfinite(phi)) else np.nan
        fp=lambda pl,E0: Af._fixed_point(lambda E: lev(W.run(-(2*E*U-U*U),pl,f=W.f_order)),E0,tol=3e-5,it=12)
        E0=fp(0.0,0.85*M); sh=[fp(pl,E0)-E0 for pl in (0.5,1.0,1.5)]
        print('мир R=%4.1f, прибор до r=%4.1f: 1s %.4f; сдвиг при Паули ×0.5/×1/×1.5: %+.5f %+.5f %+.5f (квадратичный закон: ×4 и ×9 к первому: %.2f, %.2f)   %.0f с'%(R,Rread,E0,*sh,sh[1]/sh[0],sh[2]/sh[0],time.time()-T0),flush=True)
