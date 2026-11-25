import sys, os, math, numpy as np
sys.path.insert(0,'/home/claude/goldlab'); sys.path.insert(0,'/home/claude/code/algebra')
from slices import *
os.environ['ONLY1']=''
exec(open('he_lin.py').read().split("E1=0.9*m; w1=lev_hinv")[0])
m6=sel.copy()
def lev_sl(phi,full=False):
    ts,Y,_=channel_signals(t,phi.astype(complex),kk.clip(0,5),6,m6)
    om,ga,amp,rel=fit_modes(ts,Y,[0.9,-0.9,0.0,4.8,-4.8],bound_g=0.3)
    if full: return om,ga,amp,rel
    i=np.argmin(np.abs(np.abs(om)-0.9)+(amp<0.3*amp.max())*10); return abs(om[i])
for E in (0.86,0.9147,0.96):
    om,ga,amp,rel=lev_sl(phi_of(E),True); print('E=%.4f: '%E+' '.join('(%.4f,%.3f,%.2g)'%z for z in zip(om,ga,amp))+' невязка %.3f; hinv(корзины) %.4f'%(rel,lev_hinv(phi_of(E))),flush=True)
def fixed(Uv,E=0.9,rd=lev_sl):
    global U
    E1=E; w1=rd(phi_U(E1,Uv)); E2=w1; w2=rd(phi_U(E2,Uv))
    for it in range(10):
        F1=w1-E1; F2=w2-E2
        if abs(F2)<1e-6 or F2==F1: break
        E3=E2-F2*(E2-E1)/(F2-F1); E1,w1=E2,w2; E2=E3; w2=rd(phi_U(E2,Uv))
    return E2
def phi_U(E,Uv):
    A=np.eye(n)-G*(-(2*E*Uv-Uv*Uv)/rho)[None,:]; return solve_triangular(A,Gf,lower=True,unit_diagonal=True,check_finite=False)
E0=fixed(U); print('E0 (срезы) = %.5f'%E0,flush=True)
for dU in (-0.02,0.02):
    print('  калибровка δU=%+.2f: dE/dδU = %.4f'%(dU,(fixed(U+dU,E0+dU)-E0)/dU),flush=True)
np.save('he_E0_sl.npy',np.array([E0]))
