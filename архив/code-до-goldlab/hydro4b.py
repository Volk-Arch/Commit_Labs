#!/usr/bin/env python3
"""ВОДОРОД 3+1 — длинное окно: экономные связи (`links_sparse.py`), область — цилиндр радиуса Rc ∩ конусы источника/наблюдения.
Остальное как в `hydro4.py`: Джонстон по связям, прямая нить Вильсона, ветвь частицы e^{+iEt}, вес формы 1s.
Сравниваются уровень 1s и сдвиг относительно свободного пика (сдвиг меньше зависит от смещения пика коротким окном)."""
import os, sys, math, time, numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
sys.argv = sys.argv[:1]
from gold4 import points_in_box, r_for_density
from links_sparse import sparse_links
rho = float(os.environ.get('RHO', 1.0)); H = float(os.environ.get('H', 24)); Rs = float(os.environ.get('RS', 4.0)); Rc = float(os.environ.get('RC', 9.0))
m, al, a = 1.0, float(os.environ.get('AL', 0.45)), float(os.environ.get('A', 0.5)); a0 = 1 / (m * al)
P = points_in_box([(-0.6, H + 0.1), (-Rc, Rc), (-Rc, Rc), (-Rc, Rc)], r_for_density(rho))
r = np.linalg.norm(P[:, 1:], axis=1)
P = P[r <= np.minimum(Rc, np.minimum(Rs + np.maximum(P[:, 0], 0) + 0.6, Rc + (H - P[:, 0])))]; P = P[np.argsort(P[:, 0])]; n = len(P)
T0 = time.time(); I_, J_ = sparse_links(P, rho, float(os.environ.get('TC', 2.1)), progress=lambda j, n: print(f'  связи: {j}/{n}, {time.time() - T0:.0f} с', flush=True))
print(f'ρ = {rho}, H = {H}, цилиндр {Rc}, источник {Rs}: событий {n}; связей {len(I_)} ({len(I_) / n:.0f} на событие); {time.time() - T0:.0f} с'); sys.stdout.flush()
starts = np.searchsorted(J_, np.arange(n + 1)); coef = math.sqrt(rho) / (2 * math.pi * math.sqrt(6)); b = -m * m / rho
def wilson(Uf):
    gx = np.array([-0.861136, -0.339981, 0.339981, 0.861136]); gw = np.array([0.347855, 0.652145, 0.652145, 0.347855])
    A, B = P[I_], P[J_]; tot = np.zeros(len(I_))
    for xg, wg in zip(gx, gw): Q = A + 0.5 * (xg + 1) * (B - A); tot += 0.5 * wg * Uf(np.linalg.norm(Q[:, 1:], axis=1))
    return np.exp(1j * tot * (B[:, 0] - A[:, 0]))
def respond(f, Uph):
    phi = np.zeros(n, complex); src = f.astype(complex).copy(); w = coef * Uph
    for j in range(n):
        s0, s1 = starts[j], starts[j + 1]
        if s1 > s0: phi[j] = (w[s0:s1] * src[I_[s0:s1]]).sum()
        src[j] = f[j] + b * phi[j]
    return phi
def level(phi, lo=0.5, hi=1.6):
    sel = (P[:, 0] > 1.5) & (P[:, 0] < H - 0.3); tt = P[sel, 0]; g = np.exp(-np.linalg.norm(P[sel, 1:], axis=1) / a0)
    u = (tt - tt.min()) / np.ptp(tt); y = np.sin(np.pi * u) ** 2 * g * phi[sel]
    ws = np.linspace(lo, hi, 2201); z = np.array([abs((y * np.exp(-1j * w * tt)).sum()) for w in ws]); i = int(np.argmax(z))
    return ws[i] + 0.5 * (z[i - 1] - z[i + 1]) / (z[i - 1] - 2 * z[i] + z[i + 1]) * (ws[1] - ws[0])
f = np.where(P[:, 0] < 0.45, np.exp(-np.linalg.norm(P[:, 1:], axis=1) / a0), 0)
w0 = level(respond(f, np.ones(len(I_)))); print(f'без поля: {w0:.4f}'); sys.stdout.flush()
w1 = level(respond(f, wilson(lambda rr: -al / np.sqrt(rr * rr + a * a))))
w2 = level(respond(f, wilson(lambda rr: +al / np.sqrt(rr * rr + a * a))))
def kg_s():
    U = lambda s: -al / math.sqrt(s * s + a * a)
    def tail(E):
        sol = solve_ivp(lambda s, y: [y[1], (m * m - (E - U(s)) ** 2) * y[0]], (0, 60), [0.0, 1.0], rtol=1e-10, atol=1e-14); return sol.y[0, -1] / (abs(sol.y[0]).max() + 1e-300)
    Es = np.linspace(0.5, 0.9995, 600); v = [tail(e) for e in Es]
    return [brentq(tail, Es[i], Es[i + 1]) for i in range(len(Es) - 1) if np.sign(v[i]) != np.sign(v[i + 1])]
kg = kg_s()
print(f'притяжение: 1s {w1:.4f} (КГ {kg[0]:.4f}); сдвиг от свободного {w1 - w0:+.4f} (КГ {kg[0] - m:+.4f}); отталкивание {w2:.4f} (сдвиг {w2 - w0:+.4f})')
