"""§451: «сошлось / разошлось» в порядке. Событие x «сошлось», если у него есть предок под итератором: x/τ — тоже событие (тень предка −τ·x′ в окне); иначе x — начало родословной:
его ничто в мире не задаёт, кроме окна («разошлось»). Потомок τx есть у каждого события всегда (тень сжимается). Проверяется: (1) доля сошедшихся не зависит от плотности (в отличие от долей меток,
§450) — сплошной предел τ⁻ᵈ; (2) даёт ли число разошедшихся событий в причинном ромбе дрожь Пуассона или оно гиперравномерно, как весь кристалл (§448).
Окружение: TS (8,16), NOBS (100), ETA (0.8)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import numbers, r_for_density, TAU, ST, SI
TS = [float(x) for x in os.environ.get('TS', '8,16').split(',')]; NOBS = int(os.environ.get('NOBS', 100)); ETA = float(os.environ.get('ETA', 0.8))
def crystal_sh(box, r, shift=None):
    """то же правило, что `world.core.crystal`, но возвращает и тень события (мир X, тень Y относительно центра окна)."""
    (tl, th), *space = box; s = [0.0] * len(box) if shift is None else list(shift)
    c, cp = numbers(tl / ST, th / ST, (s[0] - r) / SI, (s[0] + r) / SI); axes = [(c * ST, cp * SI - s[0])]
    for k, (lo, hi) in enumerate(space, 1):
        c, cp = numbers(lo, hi, s[k] - r, s[k] + r); axes.append((c, cp - s[k]))
    P = np.zeros((1, len(box))); Q = np.zeros((1, len(box)))
    for k, (c, y) in enumerate(axes):
        n = len(P); P = np.repeat(P, len(c), 0); Q = np.repeat(Q, len(c), 0)
        P[:, k] = np.tile(c, n); Q[:, k] = np.tile(y, n); keep = (Q ** 2).sum(1) <= r * r; P, Q = P[keep], Q[keep]
    return P, Q
def converged(Q, r, s):
    """есть предок: тень x/τ = −τ·(Q + s) − s… относительно центра: у предка тень −τ·x′_абс, она в окне ⟺ |−τ(Q + s) − s| ≤ r."""
    return ((-TAU * (Q + s) - s) ** 2).sum(1) <= r * r
def around(c, half, r):
    """кусок мира вокруг точки c (мировые координаты): мир центрированный (окно в центре — только он самоподобен под ×τ)."""
    return crystal_sh([(c[k] - half[k][0], c[k] + half[k][1]) for k in range(4)], r)
if __name__ == '__main__':
    rng = np.random.default_rng(1)
    print('(1) доля сошедшихся (есть предок x/τ), 3+1, куски вдали от начала; сплошной предел τ⁻⁴ = %.4f' % TAU ** -4)
    for rho in (0.25, 0.5, 1.0, 2.0, 4.0):
        r = r_for_density(rho, 4); L = 5 / rho ** 0.25; f = []
        for _ in range(6):
            c = rng.uniform(-300, 300, 4); P, Q = around(c, [(L, L)] * 4, r); f.append(converged(Q, r, np.zeros(4)).mean())
        print('   ρ = %.2f: сошлось %.4f ± %.4f' % (rho, np.mean(f), np.std(f)))
    print('(2) дрожь числа разошедшихся (начал родословных) в ромбе, наблюдатели разбросаны по миру (центр окна на месте), η = %.1f:' % ETA)
    r = r_for_density(1.0, 4); res = []
    for T in TS:
        dt, dx = T * math.cosh(ETA), T * math.sinh(ETA); hw = T / 2 * math.exp(ETA) + 0.5; Nall, Nd = [], []
        for _ in range(NOBS):
            c = rng.uniform(-1e4, 1e4, 4); P, Q = around(c, [(1.0, 1.0)] * 4, r)
            if not len(P): continue
            o = P[np.argmin(((P - c) ** 2).sum(1))]
            P, Q = crystal_sh([(o[0] - dt - 0.2, o[0] + 0.2), (o[1] - dx - hw, o[1] + hw), (o[2] - T / 2 - 0.5, o[2] + T / 2 + 0.5), (o[3] - T / 2 - 0.5, o[3] + T / 2 + 0.5)], r)
            d = P - o; e = d + np.array([dt, dx, 0, 0])
            m = (d[:, 0] < 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12) & (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12)
            Nall.append(m.sum()); Nd.append((m & ~converged(Q, r, np.zeros(4))).sum())
        Nall, Nd = np.array(Nall, float), np.array(Nd, float); res.append((Nd.mean(), Nd.std(), Nall.mean(), Nall.std()))
        print('   T = %4.1f: всех %7.1f ± %5.1f (ν %.3f); разошедшихся %7.1f ± %5.1f (ν %.3f, доля %.3f)' % (T, Nall.mean(), Nall.std(), Nall.var() / Nall.mean(), Nd.mean(), Nd.std(), Nd.var() / Nd.mean(), Nd.mean() / Nall.mean()))
    k = math.log(res[-1][1] / res[0][1]) / math.log(res[-1][0] / res[0][0]); k0 = math.log(res[-1][3] / res[0][3]) / math.log(res[-1][2] / res[0][2])
    print('   рост разброса: всех σ ∝ N^%.2f, разошедшихся σ ∝ N^%.2f (Пуассон 0.50)' % (k0, k))
    print('сошлось / разошлось: готово')
