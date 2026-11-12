"""Вес остановки κ (трек 1+1, остаток А): можно ли вывести его из порядка.
1) Тождество: частица-дефект (остановки с весом κ только на глубоких событиях D) между глубокими событиями — ровно Джонстон с b = κ на под-кристалле D:
   [Φ(I + κDΦ)⁻¹]_DD = Φ_DD(I + κΦ_DD)⁻¹ (алгебра, проверяется до машинной точности). Под-кристалл — снова золотой кристалл (плотность ρ_k), значит
   поведение частицы зависит только от κ = m²/ρ_k, а не от k: κ — универсальное безразмерное число («остановок на ячейку Комптона»).
2) Скан κ на полном кристалле (по тождеству — то же для любой глубины): прибор дисперсии (`disp11`), ω² − k² против κρ; рост огибающей.
3) Выделенное значение порядка: κ = 2 — частица есть функция Мёбиуса под-порядка, K = ½(I − μ), μ = ζ⁻¹ (ни одного числа). Читается ли она как масса?"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, numpy as np
from goldlab import worlds as Wd
from goldlab.core import numbers, ST, SI, TAU, r_for_density
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('LL', '20')); BW = float(os.environ.get('BW', '0.2'))
w = Wd.gold11(rho, L); X = w.X; o = np.argsort(X[:, 0], kind='stable'); X = X[o]; t, x = X[:, 0], X[:, 1]; n = len(X)
r = r_for_density(rho, 2); c, cp = numbers(-L / ST, L / ST, -r / SI, r / SI); d, dp = numbers(-L, L, -r, r)
tw = {round(a, 9): (b * SI) ** 2 for a, b in zip(c * ST, cp)}; xw = {round(a, 9): b ** 2 for a, b in zip(d, dp)}
Wsh = np.array([tw[round(a, 9)] + xw[round(b, 9)] for a, b in zip(t, x)])
dt_ = t[None, :] - t[:, None]; dx_ = x[None, :] - x[:, None]; C = ((dt_ > 1e-12) & (dt_ ** 2 - dx_ ** 2 > 1e-12)).astype(float); Phi = 0.5 * C
I = np.eye(n)
print('ρ=%g L=%g, событий %d' % (rho, L, n), flush=True)

# 1) тождество под-кристалла
for kE, kap in [(1, 0.25), (2, 0.25), (2, 2.0), (3, 1.0)]:
    D = Wsh <= (r * TAU ** (-kE)) ** 2; Kf = solve_triangular(I + kap * D[None, :] * Phi, Phi, lower=False, unit_diagonal=True)
    P = Phi[np.ix_(D, D)]; Ks = solve_triangular(np.eye(D.sum()) + kap * P, P, lower=False, unit_diagonal=True)
    print('тождество k=%d κ=%g: глубоких %d (доля %.4f, τ^{-2k} = %.4f); max|K_DD − Джонстон(под-кристалл, b=κ)| = %.1e (max|K| = %.2f)'
          % (kE, kap, D.sum(), D.mean(), TAU ** (-2 * kE), np.abs(Kf[np.ix_(D, D)] - Ks).max(), np.abs(Ks).max()), flush=True)
mu = solve_triangular(I + C, I, lower=False, unit_diagonal=True); K2 = solve_triangular(I + 2.0 * Phi, Phi, lower=False, unit_diagonal=True)
print('κ = 2 на всех событиях: max|K − ½(I − μ)| вне диагонали = %.1e; μ — функция Мёбиуса порядка (μ = ζ⁻¹, ζ = I + C)' % np.abs((K2 - 0.5 * (I - mu)) * (1 - I)).max(), flush=True)

# 2) скан κ прибором дисперсии
TM = float(os.environ.get('TM', '14')); XM = float(os.environ.get('XM', '14'))
sel = (dt_ > 0) & (dt_ < TM) & (np.abs(dx_) < XM); it = np.floor(dt_[sel] / BW).astype(int); ix = np.floor((dx_[sel] + XM) / BW).astype(int)
nt, nx = int(TM / BW), int(2 * XM / BW); flat = it * nx + ix; cnt = np.bincount(flat, minlength=nt * nx).reshape(nt, nx)
tb = (np.arange(nt) + 0.5) * BW; xb = (np.arange(nx) + 0.5) * BW - XM
okg = dt_ > 0; tg = np.floor(dt_[okg]).astype(int)   # для роста огибающей: max|K| по корзинам Δt шириной 1
del dt_, dx_
def disp(K, mref, KS):
    S = np.bincount(flat, weights=K[sel], minlength=nt * nx).reshape(nt, nx); G = np.where(cnt > 0, S / np.maximum(cnt, 1), 0.0); out = []
    for k in KS:
        gk = (G * np.cos(k * xb)[None, :]).sum(1) * BW; ok = tb > 0.5; w0 = math.sqrt(k * k + mref * mref)
        f = lambda p: p[0] * np.sin(p[1] * tb[ok]) / p[1] - gk[ok]; best = None
        for wg in np.linspace(0.4 * w0, 1.8 * w0, 29):
            s_ = least_squares(f, [1.0, wg], bounds=([0.05, 0.02], [20.0, 8.0]))
            if best is None or s_.cost < best.cost: best = s_
        env = np.abs(gk[(tb > TM - 3)]).max() / max(np.abs(gk[(tb > 1) & (tb < 4)]).max(), 1e-30)
        out.append((k, best.x[1], best.x[0], math.sqrt(2 * best.cost) / np.linalg.norm(gk[ok]), env))
    return out
KS = [float(v) for v in os.environ.get('KS', '0.3,0.6,0.9,1.2').split(',')]
for kap in [float(v) for v in os.environ.get('KAPS', '0.0625,0.125,0.2,0.25,0.3,0.5,1,2').split(',')]:
    K = solve_triangular(I + kap * Phi, Phi, lower=False, unit_diagonal=True); m2 = kap * rho; res = disp(K, math.sqrt(m2), KS)
    v = np.array([wv * wv - k * k for k, wv, a, rr, e in res])
    mx = np.zeros(int(2 * L) + 1); np.maximum.at(mx, tg, np.abs(K[okg])); T = np.arange(len(mx)) + 0.5; s_ = (T > 4) & (T < 2 * L - 4) & (mx > 0)
    gam = np.polyfit(T[s_], np.log(mx[s_]), 1)[0]
    print('κ = %-6g (m² = κρ = %.3f, m = %.3f; зерно √ρ = %.2f): ω² − k² = %s → среднее %.4f ± %.4f, /κρ = %.3f; невязки %s; рост огибающей %s; max|K| = %.3g; скорость роста γ = %+.3f (γ/m = %+.3f)'
          % (kap, m2, math.sqrt(m2), math.sqrt(rho), ' '.join('%.3f' % u for u in v), v.mean(), v.std(), v.mean() / m2,
             ' '.join('%.2f' % rr for k, wv, a, rr, e in res), ' '.join('%.2f' % e for k, wv, a, rr, e in res), np.abs(K).max(), gam, gam / math.sqrt(m2)), flush=True)
