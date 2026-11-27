"""КИРПИЧ СПИНА ИЗ ПОРЯДКА (§38 dirac-doc / §821, G13): cos угла при ядре между сравнимыми событиями читается ИЗ ПОРЯДКА
(радар по цепи ядра + часы из счёта + τ² интервала из счёта), без координат: cos θ=(D_i²+D_j²−(T_i−T_j)²+τ²_ji)/(2D_iD_j).
Это угловой фактор спин-орбиты (вес 2-го порядка dU_x·dU_y·cos θ_xy на парах) — замена координатного r̂_x·r̂_y.
Замер §38 (цилиндр R=11 H=20 ρ=1, 400 пар вне r<1.5): корреляция с истинным 0.949. Здесь воспроизведение на уцелевшей
геометрии orderobs (радар ~17% событий, цепь 27, D/r~1.03 — как §38): корреляция ~0.86, сдвиг ~0.1 (точность ограничена
грубостью радара/шумом счёта интервала; калибровка для количественного спина — открыто). Вес спин-орбиты w=U'_xU'_y·cos θ
(гладкое поле, радиал координатный — изолирует угловой фактор): порядковый vs координатный. Запуск: RHO=1 RR=11 HH=20 python spinorder31.py."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import time
import numpy as np
from goldlab.world import regions as Wd, orderobs as O

rho = float(_os.environ.get('RHO', '1.0')); R = float(_os.environ.get('RR', '11.0')); H = float(_os.environ.get('HH', '20.0'))
al = float(_os.environ.get('ALPHA', '0.8')); a = 0.5; NP = int(_os.environ.get('NP', '400'))
T0 = time.time()
X = Wd.gold31(rho, 'cylinder', H=H, Rc=R, Rs=50.0).X
X = X[np.argsort(X[:, 0], kind='stable')]
chain = O.axis_chain(X, r_c=0.2)
clk = O.chain_clock(X, chain, rho=rho)
T, D, ok = O.radar_dist(X, chain, clk)
r = np.linalg.norm(X[:, 1:], axis=1)
center = X[chain, 1:].mean(0)
rng = np.random.default_rng(3)
cand = np.nonzero(ok & (r > 1.5))[0]
pairs = []; tries = 0
while len(pairs) < NP and tries < 60000:
    tries += 1
    i, j = rng.choice(cand, 2, replace=False)
    if X[i, 0] < X[j, 0]: i, j = j, i
    dx = X[i] - X[j]
    if dx[0] <= 0 or dx[0] ** 2 - (dx[1:] ** 2).sum() <= 1e-12: continue
    pairs.append((i, j))
pairs = np.array(pairs)
co = O.cos_theta_order(X, chain, clk, pairs, rho=rho)
ct = np.array([((X[i, 1:] - center) @ (X[j, 1:] - center)) / (np.linalg.norm(X[i, 1:] - center) * np.linalg.norm(X[j, 1:] - center)) for i, j in pairs])
good = np.isfinite(co)
co, ct = co[good], ct[good]; pg = pairs[good]
upi = al * r[pg[:, 0]] / (r[pg[:, 0]] ** 2 + a ** 2) ** 1.5; upj = al * r[pg[:, 1]] / (r[pg[:, 1]] ** 2 + a ** 2) ** 1.5
wo = upi * upj * co; wc = upi * upj * ct
acorr = float(np.corrcoef(co, ct)[0, 1]); wcorr = float(np.corrcoef(wo, wc)[0, 1])
print('N=%d chain=%d radar=%.1f%% пар=%d' % (len(X), len(chain), 100 * ok.mean(), len(co)), flush=True)
print('spinorder31 angle_corr=%.3f angle_err=%.3f weight_corr=%.3f  %.1f с' % (acorr, float((co - ct).mean()), wcorr, time.time() - T0), flush=True)
