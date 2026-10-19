"""Масса как дефект, шаг 2 (1+1): атом Дирака/КГ из порядка (опыт orderatom, dirac-doc §13), но масса электрона — не −m²/ρ на каждом событии,
а остановки только на глубоких событиях (тень в круге r·τ^{−k}) с весом κ: m² = κ·ρ_k. Тот же мир, то же поле ядра из порядка, тот же прибор.
Вопрос: ведёт ли себя «геометрическая» масса в атоме так же, как обычная (уровень, спиновый сдвиг)?"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import sys, os, math, numpy as np
sys.path.insert(0, _ROOT)
from goldlab import worlds as Wd, fields as Fl, propagate as Pr, observe as Ob, fermions as Fe
from goldlab.core import numbers, ST, SI, TAU, r_for_density
L = float(os.environ.get('LL', '30')); F0 = 0.4; m = 1.0; k = int(os.environ.get('KK', '1')); rho = 4.0
w = Wd.gold11(rho, L); t, x = w.t, w.x; ts = -L + 10
# тень каждого события (та же формула мира)
r = r_for_density(rho, 2); c, cp = numbers(-L / ST, L / ST, -r / SI, r / SI); d, dp = numbers(-L, L, -r, r)
tw = {round(a, 9): (b * SI) ** 2 for a, b in zip(c * ST, cp)}; xw = {round(a, 9): b ** 2 for a, b in zip(d, dp)}
Wsh = np.array([tw[round(a, 9)] + xw[round(b, 9)] for a, b in zip(t, x)]); assert np.all(Wsh <= r * r + 1e-9)
deep = Wsh <= (r * TAU ** (-k)) ** 2; rk = deep.mean() * rho; kap = m * m / rk
print('мир 1+1 L=%g: %d событий; глубоких (k=%d) %.4f (τ^{−2k} = %.4f); κ = m²/ρ_k = %.3f' % (L, len(t), k, deep.mean(), TAU ** (-2 * k), kap), flush=True)
Uf, dUev, Uev, (al, be, F) = Fl.order_field11(w, 1.0, 2 * F0, (ts, L - 4))
g = lambda s: (1 + s) * np.exp(-s * s / 2); om = np.linspace(m - 0.1, m + 1.2, 2601)
m_geo = np.sqrt(kap * rho * deep)            # −m_ev²/ρ = −κ на глубоких событиях, 0 на остальных
kg = sorted(Ob.kg_levels_linear(F, m, 'even', m + 0.9, n=300) + Ob.kg_levels_linear(F, m, 'odd', m + 0.9, n=300))[0]
_, ev, _, _, _ = Fe.dirac_orbitals(lambda s: F * np.abs(s), 1.0, m, nlev=1, N=512, Lg=80, locmax=60)
print('наклон поля F = %.4f; непрерывные: КГ %.4f, Дирак %.4f (сдвиг %+.4f)' % (F, kg, ev[0], ev[0] - kg), flush=True)
for name, mm in (('обычная масса (все события)', m), ('масса из глубоких событий', m_geo)):
    E = []
    for side, ins in ((1, 1.0), (1, 0.0), (-1, 0.0)):
        phi = Pr.corner_respond_general(w.X, Uf, dUev, mm, rho, np.where(np.abs(t - ts) < 0.45, g(x), 0), side, ins)
        sel = (t > ts + 1.5) & (t < L - 8) & (np.abs(x) < 8); S = Ob.spectrum(t[sel], g(x[sel]) * phi[sel], om); S /= S.max()
        E.append(max(Ob.peaks(om, S, 0.05), key=lambda z: z[1])[0])
    print('%-28s КГ %.4f, Дирак %.4f / %.4f, спиновый сдвиг %+.4f' % (name, E[0], E[1], E[2], 0.5 * (E[1] + E[2]) - E[0]), flush=True)
