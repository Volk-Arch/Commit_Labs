import sys, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab')
exec(open('he_lin.py').read().split("A=np.eye(n)-G*(-(2*E0*U")[0])
phi=phi_of(E0)
om=np.linspace(-6,6,2401)
for k in range(6):
    s_=sel&(kk==k); b=binned(t[s_],phi[s_].astype(complex)); S=Ob.spectrum(tc,b,om); pk=sorted(Ob.peaks(om,S/S.max(),0.02),key=lambda z:-z[1])[:8]
    print('слой %d: %s'%(k,[(round(x,3),round(y,3)) for x,y in pk]))
