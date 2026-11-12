"""Q1: лэмбовский сдвиг 2s½ − 2p½ — атомные части с решётки (журнал `track31-doc` §72).
Сдвиг первого порядка (Бете, Кролл — Лэмб): E_SE(n, l) = (4α(Zα)⁴m/3πn³)·{δ_l0[ln(1/(Zα)²) + 19/30] − ln k₀(n, l) + (1 − δ_l0)(3/8)c_lj/(2l + 1)}, c = −1/l при j = l − ½;
поляризация вакуума −(4α(Zα)⁴m/15πn³)δ_l0. Атомные части — бетевские логарифмы ln k₀(2s), ln k₀(2p) — считаем на решётке счёта (квадратура Гаусса по Ланцошу, как §19; для 2p —
с переходами вниз, ln|Δ|, нормировка 2m³κ⁴/n³), при a₀/ā = 3…6, и продолжаем к шагу → 0 законом обрезки §19: L − (c ln x + d)/x. Поляризация — решётка §36 (−27.13 МГц).
Константы 19/30, −1/8 и ln(1/α²) — из релятивистской КЭД (формула, не решётка). Эталоны: ln k₀(2s) = 2.8117699, ln k₀(2p) = −0.0300167; Лэмб первого порядка ≈ 1027 МГц,
опыт 1057.8 МГц (остаток — высшие порядки α(Zα)⁵, Zα⁶ …)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import atom_states
from scipy.optimize import curve_fit

def bethe2(Ng, m, kap, steps=300):
    w, U, H, pop, X, sh = atom_states(Ng, m, kap, 6); Ry = m * kap * kap / 2
    e2 = w[1:5]; d = [np.sum(np.abs(e2 - v) < 1e-6 * abs(v)) for v in e2]; js = 1 + int(np.nonzero(np.array(d) == 1)[0][0]); jp = [j for j in range(1, 5) if j != js][0]
    out = {}
    for nm, j in (('2s', js), ('2p', jp)):
        E = w[j]; psi = U[:, j].reshape(sh); N = 0.0; Dsum = 0.0
        for i in range(3):
            q = pop(psi, i).ravel(); q = q - np.vdot(psi.ravel(), q) * psi.ravel(); nq = np.linalg.norm(q); v = q / nq; vp = np.zeros_like(v); b = 0.0; al = []; be = []
            for _ in range(steps):
                wv = H(v); a = np.vdot(v, wv).real; wv = wv - a * v - b * vp; b = np.linalg.norm(wv); al.append(a); be.append(b)
                if b < 1e-12: break
                vp, v = v, wv / b
            T = np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1); th, Z = np.linalg.eigh(T); wt = nq * nq * Z[0] ** 2; dl = th - E
            ok = np.abs(dl) > 1e-9 * Ry; N += np.sum(wt[ok] * dl[ok] * np.log(np.abs(dl[ok]))); Dsum += np.sum(wt[ok] * dl[ok])
        out[nm] = (N, Dsum)
    Dn = out['2s'][1]                                                                       # нормировка n = 2 тем же прибором: правило сумм 2s на решётке (в непрерывном 2m³κ⁴/n³)
    res = {k: ((N - math.log(Ry) * Ds) / Dn, Ds / (2 * m ** 3 * kap ** 4 / 8)) for k, (N, Ds) in out.items()}
    return res, (w[js] - w[jp]) / Ry

if __name__ == '__main__':
    T0 = time.time(); kap = 1.0; xs = [float(x) for x in os.environ.get('XS', '3,4,5,6').split(',')]; rows = []
    for x in xs:
        m = 1 / x; Ng = int(round(float(os.environ.get('BOX', '20')) * x)); res, split = bethe2(Ng, m, kap)
        rows.append((x, res['2s'][0], res['2p'][0])); print('a₀/ā = %.0f (окно %d): ln k₀(2s) = %.4f (правило сумм решётки %.4f от непрерывного 2m³κ⁴/n³), ln k₀(2p) = %.4f (%.1e); 2s − 2p на решётке %.2e Ry   %.0f с'
                                                          % (x, Ng, res['2s'][0], res['2s'][1], res['2p'][0], res['2p'][1], split, time.time() - T0), flush=True)
    R = np.array(rows); f = lambda x, L, c, d: L - (c * np.log(x) + d) / x
    L2s = curve_fit(f, R[:, 0], R[:, 1], p0=(2.8, 1, 1))[0][0]; L2p = curve_fit(f, R[:, 0], R[:, 2], p0=(0, 0, 0))[0][0] if len(R) >= 3 else R[-1, 2]
    alpha = 1 / 137.035999; pref = 4 * alpha ** 5 * 0.51099895e6 / (3 * math.pi * 8) * 2.417989242e8        # 4α(Zα)⁴mc²/(3πn³) в МГц, n = 2
    VP = -27.13                                                                                                 # решётка §36 (сходимость по шагу)
    def lamb(l2s, l2p): return pref * ((math.log(1 / alpha ** 2) + 19 / 30 - l2s) - (-l2p - 1 / 8)) + VP
    print('продолжение к шагу → 0 (L − (c ln x + d)/x): ln k₀(2s) = %.4f (точно 2.8118: %+.2f %%), ln k₀(2p) = %.4f (точно −0.0300)' % (L2s, 100 * (L2s / 2.8117699 - 1), L2p), flush=True)
    print('лэмбовский сдвиг первого порядка: множитель %.2f МГц; с логарифмами решётки %.1f МГц, с точными логарифмами %.1f МГц (поляризация решётки %.2f МГц); опыт 1057.8 МГц '
          '(высшие порядки ~+30 МГц)   %.0f с' % (pref, lamb(L2s, L2p), lamb(2.8117699, -0.0300167), VP, time.time() - T0), flush=True)
