import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, numpy as np
sys.path.insert(0,_ROOT); sys.path.insert(0,_HERE)
from slices import *
os.environ['ONLY1']=''
exec(open(_os.path.join(_HERE, 'he_lin.py'), encoding='utf-8').read().split("E1=0.9*m; w1=lev_hinv")[0])
m6=sel.copy()
def lev_sl(phi,full=False):
    ts,Y,_=channel_signals(t,phi.astype(complex),kk.clip(0,5),6,m6)
    om,ga,amp,rel=fit_modes(ts,Y,[E00,-E00,0.0,4.8,-4.8],bound_g=0.3)
    if full: return om,ga,amp,rel
    i=np.argmin(np.abs(np.abs(om)-E00)+(amp<0.3*amp.max())*10); return abs(om[i])
print('U на оси (r=0): %.3f, r=1: %.3f, r=2.2: %.3f'%(U[(r<0.1)&(t>5)].mean(),U[(np.abs(r-1)<0.01)&(t>5)].mean(),U[(np.abs(r-2.236)<0.05)&(t>5)].mean()))
E00=lev_hinv(phi_of(0.9*m))
for E in ():
    om,ga,amp,rel=lev_sl(phi_of(E),True); print('E=%.4f: '%E+' '.join('(%.4f,%.3f,%.2g)'%z for z in zip(om,ga,amp))+' невязка %.3f; hinv(корзины) %.4f'%(rel,lev_hinv(phi_of(E))),flush=True)
def fixed(Uv,E=0.9,rd=lev_sl):
    rd=RD
    global U
    E1=E; w1=rd(phi_U(E1,Uv)); E2=w1; w2=rd(phi_U(E2,Uv))
    for it in range(10):
        F1=w1-E1; F2=w2-E2
        if abs(F2)<1e-6 or F2==F1: break
        E3=E2-F2*(E2-E1)/(F2-F1); E1,w1=E2,w2; E2=E3; w2=rd(phi_U(E2,Uv))
    return E2
def phi_U(E,Uv):
    A=G*((2*E*Uv-Uv*Uv)/rho).astype(G.dtype)[None,:]; np.fill_diagonal(A,1.0); return solve_triangular(A,Gf.astype(G.dtype),lower=True,unit_diagonal=True,check_finite=False).astype(np.float64)
for nm,RD in (('корзины',lev_hinv),):
    E0=fixed(U,E00); print('E0 (%s) = %.5f'%(nm,E0),flush=True)
    for dU in (-0.1,-0.05,0.05,0.1):
        print('  калибровка (%s) δU=%+.2f: dE/dδU = %.4f'%(nm,dU,(fixed(U+dU,E0+dU)-E0)/dU),flush=True)

