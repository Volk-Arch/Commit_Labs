"""Д2о: полный счёт на событиях — все четыре оси на золотых кристаллах (журнал `track31-doc` §130).
Плоскость конуса — срез-кристалл с окном, сдвинутым на (½, ½) (вершина вне события, §129); две другие оси — тоже золотой кристалл с круглым окном (не квадратная решётка), конечный круг
радиуса R_t с Дирихле. Оператор — K_конус ⊗ 1 + 1 ⊗ K_попер (обе части — котангенсные, в нормировке массами): ln det = Σ_ij ln(μ_i + λ_j + m²). Свободная энергия на единицу поперечной площади,
ΔF(k) = F_k − (k/4)F_4, 1/G = 8π·(−ΔF/δ) (линейная часть); край поперечного круга убирается подгонкой по 1/R_t. Сравнение: квадратные поперечные оси — 0.0511 (§129), всё квадратное — 0.0528."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.cone import points, geometry, spectrum
def transverse(Rt):
    P = points(os.environ.get('TKIND', 'crystal'), Rt + 3); W, A = geometry(P); inner = np.hypot(P[:, 0], P[:, 1]) <= Rt; ii = np.nonzero(inner)[0]; mp = -np.ones(len(P), int); mp[ii] = np.arange(len(ii))
    K = np.zeros((len(ii), len(ii)))
    for (i, j), w in W.items():
        if inner[i] and inner[j]: a, b = mp[i], mp[j]; K[a, a] += w; K[b, b] += w; K[a, b] -= w; K[b, a] -= w
        elif inner[i]: K[mp[i], mp[i]] += w
        elif inner[j]: K[mp[j], mp[j]] += w
    s = 1 / np.sqrt(A[ii]); return la.eigvalsh(s[:, None] * K * s[None, :]), A[ii].sum()
if __name__ == '__main__':
    T0 = time.time(); m = float(os.environ.get('MASS', '0.1')); R = float(os.environ.get('R', '12'))
    P = points('crystal_c', R + 3); W, A = geometry(P); inner = np.hypot(P[:, 0], P[:, 1]) <= R
    mu = {k: spectrum(P, W, A, inner, k) for k in (3, 4, 5)}; rows = []
    for Rt in [float(x) for x in os.environ.get('RTS', '8,11,14,17').split(',')]:
        lam, At = transverse(Rt)
        F = lambda mm: 0.5 * np.log(mm[:, None] + lam[None, :] + m * m).sum() / At
        F4 = F(mu[4]); d3 = F(mu[3]) - 0.75 * F4; d5 = F(mu[5]) - 1.25 * F4; Ginv = 8 * math.pi * (-(d3 - d5) / math.pi); rows.append((Rt, Ginv))
        print('Д2о. сечение — кристалл R = %g, поперечный кристалл R_t = %g (%d событий): 1/G = %.4f на скаляр   %.0f с' % (R, Rt, len(lam), Ginv, time.time() - T0), flush=True)
    rows = np.array(rows); c = np.polyfit(1 / rows[:, 0], rows[:, 1], 1)
    print('Д2о-итог. Все четыре оси — золотые кристаллы: 1/G → %.4f при R_t → ∞ (подгонка по 1/R_t); квадратные поперечные оси — 0.0511, всё квадратное — 0.0528 ⇒ %.2f и %.2f' % (c[1], c[1] / 0.0511, c[1] / 0.0528), flush=True)
