"""ЧАСТОТА СОБЫТИЙ НА САМОЙ ДЛИННОЙ ЦЕПОЧКЕ (журнал track31-doc §561): сколько событий одного вида приходится на единицу собственного времени цепочке, которая проходит их больше всех.
События одной тонкой метки — 4D-кристалл (окно — толстая тень), поэтому мир — world.core.crystal при плотности ρ. Ромб полувысоты h, порядок — конус Минковского,
k4 = L/(2h·ρ^{1/4}). Это «поворот на каждом событии» — верх лестницы масс без угла: зерно = k4/a_c. Контроль — посев Пуассона той же плотности.
1+1 (§563): lis11 — та же величина в плоскости движения, k₂ → 1.1283 = 2/√π; python chainrate_31.py 11 [h…].
Запуск: python chainrate_31.py 5 7 10 13 16 (h; 16 — ~5 мин); python chainrate_31.py scan — k4 при радиусах окна R0·τ^{j/8} (период самоподобия, ~2 мин)."""
import os, sys, math, time, bisect, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
def longest(X):
    X = X[np.argsort(X[:, 0])]; n = len(X); L = np.ones(n, np.int32)
    for j in range(n):
        d = X[j] - X[:j]; past = d[:, 0] > np.sqrt((d[:, 1:] ** 2).sum(1))
        if past.any(): L[j] = 1 + L[:j][past].max()
    return L.max() + 1                      # + вершина ромба (событие начала не в счёте: звеньев L)
def lis11(h, rho=1.0, shift=None):
    """1+1: самая длинная цепочка в ромбе полувысоты h кристалла плотности ρ — возрастающая подпоследовательность по световым координатам (i ≺ j ⟺ u_i < u_j и v_i < v_j);
    возвращает k₂ = L/(2h·√ρ_факт). Масса — повороты в плоскости движения (§395), поэтому верх лестницы — это число (§563)."""
    X = crystal([(-h, h)] * 2, r_for_density(rho, 2), shift=shift); X = X[np.abs(X[:, 0]) + np.abs(X[:, 1]) < h]
    u = X[:, 0] + X[:, 1]; v = X[:, 0] - X[:, 1]; o = np.lexsort((-v, u)); tails = []
    for y in v[o].tolist():
        k = bisect.bisect_left(tails, y)
        if k == len(tails): tails.append(y)
        else: tails[k] = y
    return (len(tails) + 1) / (2 * h * math.sqrt(len(X) / (2 * h * h)))

def run(hs, rho=1.0, seed=1, poisson=True):
    """[(h, событий кристалла, k4 кристалла, k4 Пуассона)] — k4 по фактической плотности событий в ромбе."""
    rng = np.random.default_rng(seed); out = []
    for h in hs:
        T0 = time.time(); V = math.pi * (2 * h) ** 4 / 24
        X = crystal([(-h, h)] * 4, r_for_density(rho, 4)); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < h]
        kc = longest(X) / (2 * h * (len(X) / V) ** 0.25); kp = None
        if poisson:
            P = rng.uniform(-h, h, (rng.poisson(rho * (2 * h) ** 4), 4)); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:], axis=1) < h]; kp = longest(P) / (2 * h * (len(P) / V) ** 0.25)
        out.append((h, len(X), kc, kp)); print('h = %g: событий %d; кристалл k4 = %.4f; Пуассон k4 = %s;  %.0f с' % (h, len(X), kc, '—' if kp is None else '%.4f' % kp, time.time() - T0), flush=True)
    return out

def scan(N=20000, seed=3):
    """k4 при радиусе окна r = R0·τ^{j/8}, j = 0…8 (R0 — окно ρ* = 0.24, центральная метка; другие метки — меньшие окна), три сдвига тени на радиус, ~N событий."""
    from goldlab.world.iterate import r_window
    tau = (1 + 5 ** .5) / 2; R0 = r_window(0.24); rng = np.random.default_rng(seed); out = []
    for j in range(9):
        r = R0 * tau ** (j / 8); ks = []
        for s in range(3):
            sh = [0.0] + list(rng.uniform(-0.3, 0.3, 3)) if s else None
            rho = len(crystal([(-3, 3)] * 4, r, shift=sh)) / 6 ** 4; h = 0.5 * (24 * N / (math.pi * rho)) ** 0.25
            X = crystal([(-h, h)] * 4, r, shift=sh); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < h]; V = math.pi * (2 * h) ** 4 / 24
            ks.append(longest(X) / (2 * h * (len(X) / V) ** 0.25))
        out.append((r / R0, ks)); print('r/R0 = %.4f: k4 = %s' % (r / R0, ' '.join('%.3f' % k for k in ks)), flush=True)
    return out

if __name__ == '__main__':
    if sys.argv[1:] == ['scan']: scan(); sys.exit()
    if sys.argv[1:2] == ['11']:
        for h in [float(a) for a in (sys.argv[2:] or ['100', '300', '1000', '2000'])]: print('1+1, h = %g: k₂ = %.5f (2/√π = %.5f)' % (h, lis11(h), 2 / math.pi ** .5), flush=True)
        sys.exit()
    run([float(a) for a in (sys.argv[1:] or ['5', '7', '10'])])
