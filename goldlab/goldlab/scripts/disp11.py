"""Прибор дисперсии (трек 1+1, А3): без источников и подгонки пакетов. Запаздывающий пропагатор K (сумма цепочек) усредняется по всем парам событий с данным
(Δt, Δx) — миллионы пар, — затем Фурье по Δx: в непрерывной теории g_k(Δt) = sin(ω_k Δt)/ω_k (Фурье от ½J0(m√(Δt² − Δx²))). Частота ω_k — подгонкой одной
синусоиды по Δt. Сверка: равномерная масса (остановки на всех событиях) и дефект (остановки только на глубоких событиях, k = 2) против √(k² + m²)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, numpy as np
sys.path.insert(0, _ROOT)
from goldlab.world import regions as Wd
from goldlab.world.core import numbers, ST, SI, TAU, r_for_density
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('LL', '20')); kap = 0.25; kE = int(os.environ.get('KE', '2')); BW = float(os.environ.get('BW', '0.2'))
w = Wd.gold11(rho, L); X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
r = r_for_density(rho, 2); c, cp = numbers(-L / ST, L / ST, -r / SI, r / SI); d, dp = numbers(-L, L, -r, r)
tw = {round(a, 9): (b * SI) ** 2 for a, b in zip(c * ST, cp)}; xw = {round(a, 9): b ** 2 for a, b in zip(d, dp)}
Wsh = np.array([tw[round(a, 9)] + xw[round(b, 9)] for a, b in zip(t, x)]); deep = Wsh <= (r * TAU ** (-kE)) ** 2; mg = math.sqrt(kap * rho * deep.mean())
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; Phi = 0.5 * ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12))
TM = float(os.environ.get('TM', '14')); XM = float(os.environ.get('XM', '14'))
sel = (dt_ > 0) & (dt_ < TM) & (np.abs(dx_) < XM); it = np.floor(dt_[sel] / BW).astype(int); ix = np.floor((dx_[sel] + XM) / BW).astype(int)
nt, nx = int(TM / BW), int(2 * XM / BW); flat = it * nx + ix; cnt = np.bincount(flat, minlength=nt * nx).reshape(nt, nx)
tb = (np.arange(nt) + 0.5) * BW; xb = (np.arange(nx) + 0.5) * BW - XM
def disp(K, label, m_ref):
    S = np.bincount(flat, weights=K[sel], minlength=nt * nx).reshape(nt, nx); G = np.where(cnt > 0, S / np.maximum(cnt, 1), 0.0)
    out = []
    for k in [float(v) for v in os.environ.get('KS', '0,0.3,0.6,0.9,1.2').split(',')]:
        gk = (G * np.cos(k * xb)[None, :]).sum(1) * BW                   # Фурье по Δx (G чётна по Δx)
        ok = tb > 0.5; w0 = math.sqrt(k * k + m_ref * m_ref)
        f = lambda p: p[0] * np.sin(p[1] * tb[ok]) / p[1] - gk[ok]
        best = None
        for wg in np.linspace(0.6 * w0, 1.5 * w0, 19):
            s_ = least_squares(f, [1.0, wg], bounds=([0.2, 0.05], [5.0, 5.0]))
            if best is None or s_.cost < best.cost: best = s_
        out.append((k, best.x[1], best.x[0], math.sqrt(2 * best.cost) / np.linalg.norm(gk[ok])))
    print('%s (m = %.4f):' % (label, m_ref)); [print('   k = %.2f: ω = %.4f (амплитуда %.3f, невязка %.3f); √(k² + m²) = %.4f; ω² − k² = %.4f' % (k, wv, a, rr, math.sqrt(k * k + m_ref ** 2), wv * wv - k * k)) for k, wv, a, rr in out]
    v = np.array([wv * wv - k * k for k, wv, a, rr in out]); print('   ω² − k²: среднее %.4f, разброс %.4f' % (v.mean(), v.std())); return out
print('ρ=%g L=%g, событий %d; пар в окне %d; глубоких (k = %d) %.3f, масса дефекта %.4f' % (rho, L, n, sel.sum(), kE, deep.mean(), mg), flush=True)
Ku = solve_triangular(np.eye(n) + (mg * mg / rho) * Phi, Phi, lower=False, unit_diagonal=True); disp(Ku, 'равномерная масса', mg)
Kg = solve_triangular(np.eye(n) + kap * deep[None, :] * Phi, Phi, lower=False, unit_diagonal=True); disp(Kg, 'дефект (остановки на глубоких)', mg)
os.environ['KS'] = os.environ.get('KS0', '0.3,0.6,0.9,1.2'); K0 = Phi; disp(K0, 'безмассовый (контроль: ω = k)', 0.0)
