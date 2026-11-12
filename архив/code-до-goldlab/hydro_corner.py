#!/usr/bin/env python3
"""«Водород» (s-уровни) со связью «уголок + вставка» (`corner.py`): острое и мягкое ядро. U = −α/√(x² + a²)."""
import os, sys, math, numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
from corner import respond
rho, Lw, m = 4.0, float(os.environ.get('LW', 44)), 1.0; ts = -Lw + 8
X = CH.sym_world(rho, Lw).X; X = X[np.argsort(X[:, 0], kind='stable')]; t, x = X[:, 0], X[:, 1]; n = len(X)
om = np.linspace(0.55, 1.2, 1301)
def spectrum(phi, g):
    sel = (t > ts + 1.5) & (t < Lw - 8) & (np.abs(x) < 8); tt, s = t[sel], g(x[sel]) * phi[sel]
    T0, T1 = tt.min(), tt.max(); u = (tt - T0) / (T1 - T0)
    win = np.where(u < 0.15, np.sin(np.pi * u / 0.3) ** 2, np.where(u > 0.85, np.sin(np.pi * (1 - u) / 0.3) ** 2, 1.0))
    return np.array([abs((win * s * np.exp(-1j * w_ * tt)).sum()) ** 2 for w_ in om]), T1 - T0
def peaks(P, thr=0.05):
    out = []
    for i in range(1, len(om) - 1):
        if P[i] > P[i - 1] and P[i] > P[i + 1] and P[i] > thr * P.max():
            A_, B_, C_ = P[i - 1], P[i], P[i + 1]; out.append((om[i] + 0.5 * (A_ - C_) / (A_ - 2 * B_ + C_) * (om[1] - om[0]), P[i] / P.max()))
    return out
def kg_odd(al, a):
    V = lambda s: -al / math.sqrt(s * s + a * a)
    def tail(E):
        sol = solve_ivp(lambda s, y: [y[1], (m * m - (E - V(s)) ** 2) * y[0]], (0, 60), [0.0, 1.0], rtol=1e-10, atol=1e-14)
        return sol.y[0, -1] / (abs(sol.y[0]).max() + 1e-300)
    Es = np.linspace(0.55, 0.9995, 900); v = [tail(e) for e in Es]
    return [brentq(tail, Es[i], Es[i + 1]) for i in range(len(Es) - 1) if np.sign(v[i]) != np.sign(v[i + 1])]
if __name__ == '__main__':
    print(f'ромб {Lw}: событий {n}; связь — световой уголок + вставка −iU′')
    for al, a in ((0.45, 0.3), (0.45, 0.1), (0.9, 1.5)):
        P_ = lambda s, al=al, a=a: -al * np.arcsinh(s / a); dU = lambda s, al=al, a=a: al * s / (s * s + a * a) ** 1.5
        kg = kg_odd(al, a)
        for sig in (1.5, 4.0):
            g = lambda s, sg=sig: s * np.exp(-s * s / (2 * sg * sg))
            f = np.where(np.abs(t - ts) < 0.45, g(x), 0)
            Pw, T = spectrum(respond(X, P_, dU, m, rho, f), g)
            print(f'α = {al}, a = {a}, σ = {sig}: пики E: ' + ' '.join(f'{e:.4f}({h:.2f})' for e, h in peaks(Pw)) + f'   | КГ: ' + ' '.join(f'{e:.4f}' for e in kg[:4])); sys.stdout.flush()
    dl = 0.5 - math.sqrt(0.25 - 0.45 ** 2)
    print('Зоммерфельд (α = 0.45, чистый 1/r): ' + ' '.join(f'{m / math.sqrt(1 + 0.45 ** 2 / (k - dl) ** 2):.4f}' for k in (1, 2, 3)) + ';  Бор: ' + ' '.join(f'{1 - 0.45 ** 2 / (2 * k * k):.4f}' for k in (1, 2, 3)))
