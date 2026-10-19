"""Швингер, шаг 2а: свободное фермионное море на кристалле = знак спектра SJ компоненты (m = 0): P₊ = Σ_{λ>0} v v†.
Непрерывный эталон в ромбе (квадрат по u, v): Im P₊(i, j) = −(1/2πρL)(1/Δu + 1/Δv) на дальних парах — коэффициент 1/2π на киральность
(«счёт» моря) не задаётся, а выходит из знака. Печать: c·2πρL (эталон 1) для нескольких L, ρ; отсечка мелких мод (√n/4π) не нужна."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, math, os, numpy as np
sys.path.insert(0, _ROOT)
from goldlab import worlds as Wd
from goldlab.causal import causal
for rho, L in [tuple(map(float, s.split(':'))) for s in os.environ.get('RL', '4:8,4:10,4:12,4:14,4:16,8:8,8:10,2:14').split(',')]:
    w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n; C = causal(w.X).astype(float)
    lam, V = np.linalg.eigh(0.5j * (C - C.T)); u = t - x; v = t + x
    du = u[:, None] - u[None, :]; dv = v[:, None] - v[None, :]; ok = (np.abs(du) > 1.5) & (np.abs(dv) > 1.5)
    f = (1 / np.where(ok, du, 1) + 1 / np.where(ok, dv, 1))[ok]; out = []
    for cut in (0.0, math.sqrt(n) / (4 * math.pi)):
        s = lam > cut; y = (V[:, s] @ V[:, s].conj().T).imag[ok]; k = (f @ y) / (f @ f); out.append('%.3f (форма %.2f)' % (-k * 2 * math.pi * rho * L, -np.corrcoef(f, y)[0, 1]))
    print('ρ=%g L=%g n=%d: коэффициент/эталон: все моды %s; с отсечкой %s' % (rho, L, n, out[0], out[1]), flush=True)
