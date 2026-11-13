"""Вакуум 3+1 из порядка (журнал track31-doc §502): Соркин — Джонстон на нашем пропагаторе. K — «J0(mτ̂) на сравнимую пару» (запаздывающий (□ + m²)^{−2}), τ̂ — счётом событий
в интервале; W₊ — положительная часть i(K − Kᵀ). Ожидание вне конуса: W = K0(mσ)/π (σ — расстояние, по нему только читаем; порядок его не знает). Мир — кристалл-ромб
(или POIS=1 — пуассоновский посев той же плотности, контроль). Печать: Re W по корзинам σ у событий в центре ромба, отношение к K0(mσ)/π.
Запуск: python vacuum31.py   (RHO = 2, HH = 5.5 — полувысота, M = 1.0, POIS = 1)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from scipy.special import k0
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.propagator import mm_dim, sj_wightman
rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '5.5')); m = float(os.environ.get('M', '1.0')); T0 = time.time()
if os.environ.get('POIS'):
    rs = np.random.default_rng(1); Y = rs.uniform(-h, h, (rs.poisson(rho * (2 * h) ** 4), 4)); X = Y[np.abs(Y[:, 0]) + np.linalg.norm(Y[:, 1:], axis=1) <= h]; kind = 'пуассоновский посев'
else:
    X = Wd.gold31(rho, 'diamond', H=2 * h).X; kind = 'кристалл'
X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X); C = causal(X); d, _ = mm_dim(C); W = sj_wightman(C, n, h, d, m)
r = np.linalg.norm(X[:, 1:], axis=1); cen = np.nonzero(np.abs(X[:, 0]) + r < 0.45 * h)[0]
dx = X[cen][:, None, :] - X[cen][None, :, :]; s2 = (dx[..., 1:] ** 2).sum(-1) - dx[..., 0] ** 2; iu = np.triu_indices(len(cen), 1); s2 = s2[iu]; Wc = W[np.ix_(cen, cen)][iu]; sp = s2 > 0.05
sig = np.sqrt(s2[sp]); wr = Wc.real[sp]; bins = np.linspace(0.2, 4.5, 16); idx = np.digitize(sig, bins)
print('%s, ρ = %g, полувысота %g, m = %g: событий %d, d̂ = %.3f, центр %d, пар вне конуса %d   %.0f с' % (kind, rho, h, m, n, d, len(cen), sp.sum(), time.time() - T0))
print('   σ     Re W     K0(mσ)/π   отношение')
for b in range(1, len(bins)):
    s = idx == b
    if s.sum() > 20: sm = sig[s].mean(); print('  %5.2f  %8.4f  %8.4f   %6.3f' % (sm, wr[s].mean(), k0(m * sm) / math.pi, wr[s].mean() / (k0(m * sm) / math.pi)))
