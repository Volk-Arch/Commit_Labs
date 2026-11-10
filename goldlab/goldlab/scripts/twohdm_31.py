"""§312: бег с двумя дублетами (бидублет (1,2,2) = тень x*, §70, несёт два дублета Хиггса; тип II — один к верху, другой к низу и лептонам), одна петля, диагональные юкавы.
Сдвиг отношений τ/b, μ/s, e/d относительно СМ (тем же кодом) переносится на точный бег §307 ⇒ множитель лептонов по поколениям при M_PS = 10^13.6 и 10^14.5 для tanβ = 1…50.
Ожидание до счёта: юкавы второго и первого поколений малы — μ/s и e/d почти не заметят второго дублета; меняется в основном τ/b (через y_t и y_b)."""
import os, sys, numpy as np
_D = os.path.dirname(os.path.abspath(__file__))
from scipy.integrate import solve_ivp
src = open(os.path.join(_D, 'running_31.py'), encoding='utf-8').read(); g = {}; exec(src[:src.index('ref16 =')], g)
masses, m0, g0, v, MZ, U, D, E = (g[k] for k in ('masses', 'm0', 'g0', 'v', 'MZ', 'U', 'D', 'E'))
b2 = np.array([21 / 5, -3.0, -7.0])
def rhs(t, y):
    gg = y[:3]; yu, yd, ye = y[3:6], y[6:9], y[9:12]; k = 1 / (16 * np.pi ** 2); g1, g2, g3 = gg
    Tu = 3 * (yu ** 2).sum(); Td = 3 * (yd ** 2).sum() + (ye ** 2).sum()
    return np.concatenate([k * b2 * gg ** 3,
        k * yu * (1.5 * yu ** 2 + 0.5 * yd ** 2 + Tu - (17 / 20 * g1 ** 2 + 9 / 4 * g2 ** 2 + 8 * g3 ** 2)),
        k * yd * (1.5 * yd ** 2 + 0.5 * yu ** 2 + Td - (1 / 4 * g1 ** 2 + 9 / 4 * g2 ** 2 + 8 * g3 ** 2)),
        k * ye * (1.5 * ye ** 2 + Td - (9 / 4 * g1 ** 2 + 9 / 4 * g2 ** 2))])
def ratios2(mu, tb):
    sb, cb = tb / np.sqrt(1 + tb ** 2), 1 / np.sqrt(1 + tb ** 2)
    y0 = np.concatenate([g0, [np.sqrt(2) * m0[q] / (v * sb) for q in U], [np.sqrt(2) * m0[q] / (v * cb) for q in D + E]])
    s = solve_ivp(rhs, (0, np.log(mu / MZ)), y0, rtol=1e-10, atol=1e-14); y = s.y[:, -1]
    if not np.all(np.isfinite(y)) or s.status != 0 or y[5] > 3: return None
    m = dict(zip(U + D + E, y[3:])); return np.array([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']]), m['t']
def ratiosSM(mu):
    m = masses(mu); return np.array([m['τ'] / m['b'], m['μ'] / m['s'], m['e'] / m['d']])
T = {12: (0.76e-5, 1.52e-4, 0.720e-2, 2.7996e-6, 5.8977e-4, 1.0017e-2), 16: (0.65e-5, 1.31e-4, 0.607e-2, 2.6952e-6, 5.6779e-4, 0.9644e-2)}
R = {k: np.array([v_[5] / v_[2], v_[4] / v_[1], v_[3] / v_[0]]) for k, v_ in T.items()}
xa = np.array([-0.059, 0.523, -0.965]); cry = np.abs(1 + 1.5 * xa) / np.abs(1 - 0.5 * xa)
for lm in (13.57, 14.5):
    w = (lm - 12) / 4; Rp = np.exp((1 - w) * np.log(R[12]) + w * np.log(R[16])); rs = ratiosSM(10 ** lm)
    print('M_PS = 10^%.2f: СМ (точный бег) — множитель τ, μ, e = %s' % (lm, ' '.join('%.3f' % x for x in Rp / cry)))
    for tb in (1, 2, 5, 10, 20, 30, 40, 50, 60):
        r = ratios2(10 ** lm, tb)
        if r is None: print('   tanβ = %2d: юкава верха уходит в полюс' % tb); continue
        f = Rp * (r[0] / rs) / cry
        print('   tanβ = %2d (два дублета): τ, μ, e = %.3f %.3f %.3f | τ и μ расходятся на %+.0f %%' % (tb, *f, 100 * (f[0] / f[1] - 1)))
print('два дублета: готово')
