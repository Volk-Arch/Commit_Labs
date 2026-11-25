import sys, numpy as np
sys.path.insert(0,'/home/claude/code')
from rt_ode import integrate
for dA in (0.005, 0.01):
    o,worst=integrate(1.0,1.0,10.0,300.0,dA=dA,n=3000)
    r=o[:,0]; v2=o[:,4]; ex=v2*r-1.0*r/(r-2)        # «добавочная масса» = v² r − M_Kepler
    ok=np.isfinite(ex)&(ex>0)
    sel=np.searchsorted(r,[20,40,80,160,290])
    print(f'δA = {dA}: невязка {worst:.1e}; добавочная масса M_доп(r) = v²r − M: '+' '.join(f'r={r[i]:.0f}:{ex[i]:.3f}' for i in sel))
    lr=np.log(r[ok]); le=np.log(ex[ok]); m=(r[ok]>30)
    print(f'   наклон log M_доп / log r (r > 30): {np.polyfit(lr[m],le[m],1)[0]:.2f} (оценка в slice-doc: 1.5); m_eff (из h) при r = 290: {o[sel[-1],3]:.3f}; ε, p_r, p_t: {o[sel[2],5]:.1e} {o[sel[2],6]:.1e} {o[sel[2],7]:.1e}')
