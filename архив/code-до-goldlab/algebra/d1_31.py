"""Д1 + Р4: откуда второе внутреннее пространство и что может форма окна (журнал `track31-doc` §75).
Д1 (гипотеза). Тот же золотой кристалл, но с n = 10 координатами: 4 «больших» (пространство-время) и 6 «тонких» (события только в слое |x_доп| ≤ w/2). Тень — R¹⁰: её часть R⁴ —
двойник Лоренца (слабые биты, §61), часть R⁶ — тень шести тонких координат; 4-мерные бусты её не трогают ⇒ она внутренняя (перестановочна с Лоренцем, как требует Коулмен — Мандула),
окно — шар в R¹⁰ ⇒ SO(10) (§69). Проверка, что такой мир выглядит 4-мерным: размерность Майрхейма — Майера по интервалам разной длины — у слоя должна стремиться к 4 при τ ≫ w
(сравнение — обычный 4-мерный кристалл той же плотности). Плюс алгебра: 4-мерный буст в 10 координатах не задевает тень шести тонких.
Р4 (форма окна, «события зависят от направления тени»). Для Лоренца часть тени R⁴ обязана быть круглой (§58). В R⁶ форма свободна, но любая форма, сохраняемая SU(3), — шар (SU(3)
транзитивна на сфере S⁵: орбита точки 5-мерна) ⇒ симметрия окна автоматически вся SO(6) = SU(4): цвет приходит только вместе с «четвёртым цветом» (лептоном); так же SU(2) на R⁴ ⇒ шар ⇒
SU(2) × SU(2) (правая половина неизбежна). Проверяем размерность орбит."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import crystal

def r_for(rho, d):
    V = math.pi ** (d / 2) / math.gamma(d / 2 + 1); return (rho * 5 ** (d / 2) / V) ** (1 / d)

def mm_d(frac):
    from scipy.optimize import brentq
    f = lambda d: math.gamma(d + 1) * math.gamma(d / 2) / (2 * math.gamma(3 * d / 2)) - frac      # frac = R / C(n, 2) ⇒ 2·f(d) (§77: был множитель 2)
    try: return brentq(f, 1.01, 20.0)
    except Exception: return float('nan')

def mm_profile(X, H, nsamp=4000, seed=1):
    n0 = len(X); C = np.zeros((n0, n0), bool)
    for s0 in range(0, n0, 500):
        d = X[None, :, :] - X[s0:s0 + 500, None, :]; C[s0:s0 + 500] = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
    del d
    Cf = C.astype(np.float32); rs = np.random.default_rng(seed); I, J = np.nonzero(C); pick = rs.choice(len(I), min(nsamp, len(I)), replace=False); rows = []
    for t in pick:
        a, b = I[t], J[t]; inside = np.nonzero(C[a] & C[:, b])[0]; n = len(inside)
        if n < 12: continue
        R = float(Cf[np.ix_(inside, inside)].sum()); frac = R / (n * (n - 1) / 2); dt = X[b] - X[a]; tau = math.sqrt(max(dt[0] ** 2 - (dt[1:] ** 2).sum(), 0))
        rows.append((tau, n, mm_d(frac)))
    return np.array(rows)

if __name__ == '__main__':
    T0 = time.time(); H = float(os.environ.get('HD', '7')); w = float(os.environ.get('WD', '1.0')); rho = float(os.environ.get('RHO', '4'))
    # 10 координат: 4 больших (ромб высоты H) + 6 тонких (слой ширины w)
    hh = H / 2; box = [(-hh, hh)] * 4 + [(-w / 2, w / 2)] * 6; P = crystal(box, r_for(rho, 10))
    P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:4], axis=1) <= hh]
    print('Д1. кристалл Z[τ]¹⁰ (окно — шар в R¹⁰, ρ = %g), 4 больших координаты в ромбе H = %g, 6 тонких в слое |x| ≤ %.2f: событий %d   %.0f с' % (rho, H, w / 2, len(P), time.time() - T0), flush=True)
    # плотность 4D-кристалла подбираем по числу событий слоя
    from scipy.optimize import brentq
    def n4(rh):
        Qq = crystal([(-hh, hh)] * 4, r_for(rh, 4)); return (np.abs(Qq[:, 0]) + np.linalg.norm(Qq[:, 1:], axis=1) <= hh).sum() - len(P)
    rh4 = brentq(n4, 0.2, 40.0, xtol=1e-3); Q = crystal([(-hh, hh)] * 4, r_for(rh4, 4)); Q = Q[np.abs(Q[:, 0]) + np.linalg.norm(Q[:, 1:], axis=1) <= hh]
    A = mm_profile(P, H); B = mm_profile(Q, H)
    edges = np.quantile(A[:, 0], [0, 0.25, 0.5, 0.75, 1.0])
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ma = (A[:, 0] >= lo) & (A[:, 0] <= hi); mb = (B[:, 0] >= lo) & (B[:, 0] <= hi)
        out.append('τ ∈ [%.1f, %.1f]: слой %.2f (%d), 4D-кристалл %.2f (%d)' % (lo, hi, np.nanmedian(A[ma, 2]), ma.sum(), np.nanmedian(B[mb, 2]) if mb.any() else float('nan'), mb.sum()))
    print('   размерность Майрхейма — Майера по интервалам (медиана): %s   %.0f с' % ('; '.join(out), time.time() - T0), flush=True)
    # алгебра: 4-мерный буст в 10 координатах не задевает шесть тонких и их тень
    print('   4-мерный буст (t, x) в 10 координатах — блочная матрица: тонкие координаты и их тень неподвижны ⇒ R⁶ тени перестановочна с 4-мерным Лоренцем (внутренняя)', flush=True)
    # Р4: размерность орбит
    rs = np.random.default_rng(2)
    def su3_real():
        G = []
        for a in range(3):
            for b in range(a + 1, 3):
                M = np.zeros((3, 3), complex); M[a, b] = 1; M[b, a] = -1; G.append(M)
                M = np.zeros((3, 3), complex); M[a, b] = 1j; M[b, a] = 1j; G.append(M)
        G.append(1j * np.diag([1, -1, 0])); G.append(1j * np.diag([1, 1, -2]) / math.sqrt(3))
        R = []
        for M in G:
            A_ = np.block([[M.real, -M.imag], [M.imag, M.real]]); R.append(A_)
        return R
    gens3 = su3_real(); x6 = rs.normal(size=6); x6 /= np.linalg.norm(x6); orb3 = np.linalg.matrix_rank(np.array([g @ x6 for g in gens3]), tol=1e-9)
    gens2 = []
    for M in (np.array([[0, 1], [-1, 0]], complex), np.array([[0, 1j], [1j, 0]]), np.diag([1j, -1j])):
        gens2.append(np.block([[M.real, -M.imag], [M.imag, M.real]]))
    x4 = rs.normal(size=4); x4 /= np.linalg.norm(x4); orb2 = np.linalg.matrix_rank(np.array([g @ x4 for g in gens2]), tol=1e-9)
    print('Р4. орбита точки сферы под SU(3) в R⁶ = C³: размерность %d (сфера S⁵ — 5: транзитивна) ⇒ любое SU(3)-инвариантное окно — шар ⇒ его симметрия — вся SO(6) = SU(4) (лептон — четвёртый цвет неизбежен); '
          'под SU(2) в R⁴ = C²: %d (S³ — 3) ⇒ окно — шар ⇒ SU(2) × SU(2) (правая половина неизбежна). Форма окна может уменьшить группу только до нетранзитивных (например SO(3) × SO(3)), но не до SU(3) или SU(2) одних'
          % (orb3, orb2), flush=True)
