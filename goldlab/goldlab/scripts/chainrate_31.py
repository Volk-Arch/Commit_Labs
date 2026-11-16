"""ЧАСТОТА СОБЫТИЙ НА САМОЙ ДЛИННОЙ ЦЕПОЧКЕ (журнал track31-doc §561): сколько событий одного вида приходится на единицу собственного времени цепочке, которая проходит их больше всех.
События одной тонкой метки — 4D-кристалл (окно — толстая тень), поэтому мир — world.core.crystal при плотности ρ. Ромб полувысоты h, порядок — конус Минковского,
k4 = L/(2h·ρ^{1/4}). Это «поворот на каждом событии» — верх лестницы масс без угла: зерно = k4/a_c. Контроль — посев Пуассона той же плотности.
Запуск: python chainrate_31.py 5 7 10 13 16 (h; 16 — ~5 мин)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
def longest(X):
    X = X[np.argsort(X[:, 0])]; n = len(X); L = np.ones(n, np.int32)
    for j in range(n):
        d = X[j] - X[:j]; past = d[:, 0] > np.sqrt((d[:, 1:] ** 2).sum(1))
        if past.any(): L[j] = 1 + L[:j][past].max()
    return L.max() + 1                      # + вершина ромба (событие начала не в счёте: звеньев L)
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

if __name__ == '__main__':
    run([float(a) for a in (sys.argv[1:] or ['5', '7', '10'])])
