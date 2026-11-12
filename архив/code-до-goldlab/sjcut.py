#!/usr/bin/env python3
"""ЧТО ВЫБИРАЕТ ЧИСЛО МОД SJ. Гипотеза: срезка — это частота дискретности. Мода SJ с собственным числом λ имеет частоту
ω = c_λ/λ (для света λ·ω ≈ const — energy.py). Моды быстрее, чем мир «успевает» тикать (ω ≳ √ρ — обратный шаг
решётки событий), не разрешаются ⇒ их и надо отбросить. Тогда предельная частота ω* = c_λ/λ* должна быть ∝ √ρ,
а не зависеть от размера мира.
Замер: для миров разного размера Lw и плотности ρ (золото) — пакет покоя массы m; P_S на срезах толщины 1 при
сохранении M самых медленных мод; M* = наибольшее M, при котором min P_S ≥ 0.98; ω* = c_λ/λ_{M*}; сравнение с
порогом ААС λ > √N/4π."""
import sys, math, numpy as np
from scipy.linalg import eigh
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from sj import slice_prob
sys.argv = _a
m = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
for rho, Lw in ((2.0, 12.0), (2.0, 16.0), (4.0, 8.0), (4.0, 12.0), (8.0, 8.0), (8.0, 10.0)):
    X = CH.sym_world(rho, Lw).X; n = len(X)
    d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)
    Phi = 0.5 * C; K = np.linalg.solve(np.eye(n) - (-m * m / rho) * Phi.T, Phi.T).T
    lam, V = eigh(1j * (K - K.T)); o = np.argsort(-lam); lam, V = lam[o], V[:, o]; npos = (lam > 0).sum()
    # c_λ для света в этом мире: λ·ω у медленных мод безмассового поля (ω из подгонки плоской волной)
    K0 = np.linalg.solve(np.eye(n), Phi.T).T; l0, V0 = eigh(1j * (K0 - K0.T)); o0 = np.argsort(-l0)[:12]
    WG = np.linspace(0.05, 4, 80)
    def wfit(v):
        best = 0, 0
        for wv in WG:
            for kv in (-wv, wv):
                z = abs(np.sum(v * np.exp(1j * (wv * X[:, 0] - kv * X[:, 1]))))
                if z > best[0]: best = (z, wv)
        return best[1]
    cl = np.median([l0[i] * wfit(V0[:, i]) for i in o0[2:12]])
    t0 = -Lw * 0.6; band = np.nonzero((np.abs(X[:, 0] - t0) < 0.45) & (np.abs(X[:, 1]) < Lw * 0.3))[0]; f = np.zeros(n, complex); f[band] = 1
    slices = [t0 + s for s in np.arange(1.0, Lw * 1.2, Lw * 0.25)]
    def minP(M):
        Wm = (V[:, :M] * lam[:M]) @ V[:, :M].conj().T
        return min(slice_prob(Wm, f, np.nonzero(np.abs(X[:, 0] - ts) < 0.5)[0])[0] for ts in slices)
    Ms = sorted(set(int(x) for x in np.geomspace(5, npos, 14)))
    vals = [(M, minP(M)) for M in Ms]
    good = [M for M, p in vals if p >= 0.98]; lo_ = max(good) if good else 1
    bad = [M for M, p in vals if p < 0.98 and M > lo_]; hi_ = min(bad) if bad else npos
    while hi_ - lo_ > 1:                                           # уточняем M* делением пополам
        mid = (lo_ + hi_) // 2
        if minP(mid) >= 0.98: lo_ = mid
        else: hi_ = mid
    Mstar = lo_
    aas = math.sqrt(n) / (4 * math.pi); Maas = int((lam > aas).sum())
    wstar = cl / lam[Mstar - 1] if Mstar else float('nan')
    print(f'ρ = {rho}, Lw = {Lw}: N = {n}, мод {npos}; c_λ = {cl:.1f}; M* (min P_S ≥ 0.98) = {Mstar}, ω* = {wstar:.2f}, ω*/√ρ = {wstar / math.sqrt(rho):.2f}; '
          f'ААС: {Maas} мод; min P_S по M: ' + ' '.join(f'{M}:{p:.2f}' for M, p in vals[::2]))
    sys.stdout.flush()
