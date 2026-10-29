"""Идея «верх/низ = плоскость толстой тени с осью времени против чисто пространственной». В тени ось времени масштабирована (t′·SI, SI = 1/√τ), решётка тени
анизотропна на масштабе шага; на малых (глубоких) окнах это может различать два слабых бита (две плоскости SO(4) тени). Счёт: события кристалла 3+1 в ящике, тени (t̃′, x′, y′, z′);
доли глубоких по k для шара (справочно, ≈ τ⁻⁴ᵏ), для 2D-дисков в плоскости (t̃′, x′) и в плоскости (y′, z′) (и (x′, y′) для сверки изотропии пространственных), и для 1D |t̃′| < r_k против |x′| < r_k.
Запуск из goldlab: PYTHONUTF8=1 python checks/timeplane31.py   [H=10 A=10]"""
import os, sys, math, numpy as np
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(_H, '..'))
from goldlab import core
TAU = (1 + 5 ** 0.5) / 2; r = core.r_for_density(1.0, 4); Hh = float(os.environ.get('H', '10')); A = float(os.environ.get('A', '10'))
ct, cpt = core.numbers(-Hh / core.ST, Hh / core.ST, -r / core.SI, r / core.SI); t_, tp = ct * core.ST, cpt * core.SI
cx, cpx = core.numbers(-A, A, -r, r)
# все четвёрки с Σ тень² ≤ r² (как crystal(), по осям с отбрасыванием)
P = np.array([[tp_] for tp_ in tp]); keep = (P ** 2).sum(1) <= r * r; P = P[keep]
for ax in range(3):
    P = np.repeat(P, len(cpx), 0); col = np.tile(cpx, len(P) // len(cpx)); P = np.column_stack([P, col]); P = P[(P ** 2).sum(1) <= r * r]
n = len(P); print('событий %d в ящике t ∈ ±%g, x,y,z ∈ ±%g (плотность %.3f); r = %.4f; шаг решётки тени по времени SI = %.3f' % (n, Hh, A, n / (2 * Hh * (2 * A) ** 3), r, core.SI), flush=True)
print('%-34s %s' % ('доля глубоких', '  '.join('k=%d' % k for k in range(4))))
for nm, cond in (('шар 4D', lambda rk: (P ** 2).sum(1) < rk * rk), ('диск (t̃′, x′)', lambda rk: P[:, 0] ** 2 + P[:, 1] ** 2 < rk * rk), ('диск (y′, z′)', lambda rk: P[:, 2] ** 2 + P[:, 3] ** 2 < rk * rk),
                 ('диск (x′, y′)', lambda rk: P[:, 1] ** 2 + P[:, 2] ** 2 < rk * rk), ('отрезок |t̃′|', lambda rk: np.abs(P[:, 0]) < rk), ('отрезок |x′|', lambda rk: np.abs(P[:, 1]) < rk)):
    fr = [cond(r * TAU ** (-k)).mean() for k in range(4)]; print('%-34s %s' % (nm + ':', '  '.join('%.4f' % f for f in fr)))
ft = [(P[:, 0] ** 2 + P[:, 1] ** 2 < (r * TAU ** (-k)) ** 2).mean() for k in range(4)]; fs = [(P[:, 2] ** 2 + P[:, 3] ** 2 < (r * TAU ** (-k)) ** 2).mean() for k in range(4)]
print('отношение (плоскость с временем)/(пространственная) по k: %s;  τ⁻²ᵏ = %s' % ('  '.join('%.3f' % (a / b) for a, b in zip(ft, fs)), '  '.join('%.4f' % TAU ** (-2 * k) for k in range(4))))
