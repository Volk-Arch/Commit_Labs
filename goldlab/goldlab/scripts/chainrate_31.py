"""ЧАСТОТА СОБЫТИЙ НА САМОЙ ДЛИННОЙ ЦЕПОЧКЕ (журнал track31-doc §561, §592): сколько событий одного вида приходится на единицу собственного времени цепочке, которая проходит их больше всех.
События одной тонкой метки — 4D-кристалл (окно — толстая тень), поэтому мир — world.core.crystal при плотности ρ. Ромб полувысоты h, порядок — конус Минковского,
k₄ = L/(T·ρ_факт^{1/4}), T = t_last − t_first самой цепочки. Проверка §592: цепочка проходит каждый слой времени между своими концами.
Точно k_d = (2r/√5)/ρ_d^{1/d}, ρ_d = V_шара(d)·r^d/5^{d/2}; радиус окна сокращается: k₂ = 2/√π, k₄ = 1.341877. Контроль — посев Пуассона.
Запуск: python chainrate_31.py 5 7 10 13 16; python chainrate_31.py 11 [h…] — 1+1; python chainrate_31.py scan — период самоподобия окна."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
from goldlab.world import stream as WS

def longest(X):
    """Индексы событий самой длинной цепочки, по времени от первого к последнему."""
    return WS.longest(X)

def exact_k(dim):
    """k_d = (2r/√5)/ρ_d^{1/d}; запись через r = 1 показывает, что радиус сокращается."""
    rho = math.pi ** (dim / 2) / math.gamma(dim / 2 + 1) / 5 ** (dim / 2)
    return 2 / math.sqrt(5) / rho ** (1 / dim)

def rate(X, volume, check_layers=False, details=False):
    """L/(T·ρ_факт^(1/d)); T — между фактическими концами цепочки, а не номинальная высота ромба."""
    ch = longest(X); t = X[ch, 0]; T = float(t[-1] - t[0]); rho = len(X) / volume
    layers = np.unique(np.round(X[:, 0], 9))
    if check_layers:
        between = layers[(layers >= t[0] - 1e-9) & (layers <= t[-1] + 1e-9)]
        assert len(ch) == len(between), 'самая длинная цепочка пропускает слои времени: %d из %d' % (len(ch), len(between))
    out = len(ch) / (T * rho ** (1 / X.shape[1]))
    if details: return out, dict(L=len(ch), T=T, layers=len(layers), span=float(layers[-1] - layers[0]), rho=rho)
    return out

def lis11(h, rho=1.0, shift=None):
    """k₂ в плоскости движения: фактические концы цепочки и плотность; проверка — каждый слой времени пройден."""
    X, rf = WS.diamond(h, 2, rho, shift); return rate(X, 2 * h * h, check_layers=True)

def run(hs, rho=1.0, seed=1, poisson=True):
    """[(h, событий кристалла, k4 кристалла, k4 Пуассона)] — k4 по фактической плотности и времени цепочки."""
    rng = np.random.default_rng(seed); out = []
    for h in hs:
        T0 = time.time(); V = math.pi * (2 * h) ** 4 / 24; r = r_for_density(rho, 4)
        X = crystal([(-h, h)] * 4, r); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < h]
        kc, d = rate(X, V, check_layers=True, details=True); kp = None
        if poisson:
            P = rng.uniform(-h, h, (rng.poisson(rho * (2 * h) ** 4), 4)); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:], axis=1) < h]; kp = rate(P, V)
        d0 = 2 * r / math.sqrt(5)
        print('  слои ромба: %d / %.6f = %.6f; теория 2r/√5 = %.6f; ρ_факт/ρ = %.6f' % (d['layers'], d['span'], d['layers'] / d['span'], d0, d['rho'] / rho), flush=True)
        print('  L − (2r/√5)·T = %+.3f — конечный остаток, не поправка L → L−1' % (d['L'] - d0 * d['T']), flush=True)
        out.append((h, len(X), kc, kp)); print('h = %g: событий %d; кристалл k4 = %.4f (точно %.6f); Пуассон k4 = %s;  %.0f с' % (h, len(X), kc, exact_k(4), '—' if kp is None else '%.4f' % kp, time.time() - T0), flush=True)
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
            ks.append(rate(X, V, check_layers=True))
        out.append((r / R0, ks)); print('r/R0 = %.4f: k4 = %s' % (r / R0, ' '.join('%.3f' % k for k in ks)), flush=True)
    return out

if __name__ == '__main__':
    if sys.argv[1:] == ['scan']: scan(); sys.exit()
    if sys.argv[1:2] == ['11']:
        for h in [float(a) for a in (sys.argv[2:] or ['100', '300', '1000', '2000'])]: print('1+1, h = %g: k₂ = %.5f (2/√π = %.5f)' % (h, lis11(h), 2 / math.pi ** .5), flush=True)
        sys.exit()
    run([float(a) for a in (sys.argv[1:] or ['5', '7', '10'])])
