"""Г2в: погрешность измеренной плотности ρ* от порогов (журнал `track31-doc` §110).
Мишень α₄/α_L на шаге (Ц2, дублет) пересчитывается с порогами: тяжёлые поля ступени Пати — Салама — при M_R·k₁, масштаб ломки — M_P/(2√α₄⁻¹)·k₂, k₁, k₂ ∈ {1/3, 1, 3};
разброс мишени ⇒ разброс ρ* (самодуальный куб, `g3_31.stats`) и шага по Калуце — Клейну."""
import os, sys, math, numpy as np
from fractions import Fraction as Fr
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2_31 as B
from g3_31 import stats
from g2_31 import rho_of_r

def target(k1, k2, brk='дублет'):
    b, Bm = B.ps_coeffs(brk, Fr(1, 2)); M = 8e17
    for it in range(60):
        tS = math.log(M / B.MZ)
        def at(tR):
            a = B.run(B.A0, 0, tR + math.log(k1), B.bSM, B.BSM); a4 = a[2]; aL = a[1]; aR = (a[0] - 0.4 * a4) / 0.6
            return B.run(np.array([a4, aL, aR]), tR + math.log(k1), tS, b, Bm)
        ts = np.linspace(5, tS - 1, 40); v = [at(t)[1] - at(t)[2] for t in ts]; tR = None
        for i in range(len(ts) - 1):
            if v[i] * v[i + 1] <= 0: tR = brentq(lambda t: at(t)[1] - at(t)[2], ts[i], ts[i + 1]); break
        if tR is None: return None
        x = at(tR); Mn = k2 * B.MP / (2 * math.sqrt(x[0]))
        if abs(Mn / M - 1) < 1e-7: break
        M = Mn
    return x[1] / x[0], B.MZ * math.exp(tR), M

if __name__ == '__main__':
    out = []
    for k1 in (1 / 3, 1, 3):
        for k2 in (1 / 3, 1, 3):
            r = target(k1, k2)
            if r: out.append((k1, k2, *r)); print('   пороги k(M_R) = %.2f, k(ломки) = %.2f: мишень %.4f, M_R = %.2e, M_ломки = %.2e' % (k1, k2, *r), flush=True)
    ts_ = [o[2] for o in out]; lo, hi = min(ts_), max(ts_)
    f = lambda rho, t: stats(rho)['ratio'] - t
    edges = [(1 + 5 ** 0.5) / 2, 2.0, 5 ** 0.5]; rr = []
    for t in (lo, hi):
        got = float('nan')
        for e0, e1 in zip(edges[:-1], edges[1:]):
            a, b = rho_of_r(e0) * 1.0005, rho_of_r(e1) * 0.9995
            if f(a, t) * f(b, t) <= 0: got = brentq(lambda rho: f(rho, t), a, b, xtol=1e-5); break
        rr.append(got)
    print('Г2в-итог. пороги в 3 раза в обе стороны: мишень %.3f…%.3f (без порогов 0.8615) ⇒ ρ* = %.2f…%.2f (центр 1.126; нижний край — уже на золотом алфавите, верхний — на ступени из 9 значений); '
          'разброс M_R %.1e…%.1e ГэВ' % (lo, hi, np.nanmin(rr), np.nanmax(rr), min(o[3] for o in out), max(o[3] for o in out)), flush=True)
