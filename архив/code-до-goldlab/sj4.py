#!/usr/bin/env python3
"""СВЕТ И ВАКУУМ SJ В 3+1 НА ЗОЛОТОМ КРИСТАЛЛЕ (пропагатор Джонстона по связям).
Область — причинный ромб |T| + |r| ≤ H/2. K = Φ(I − bΦ)⁻¹, Φ = (√ρ/(2π√6))·L, b = −m²/ρ; iΔ = i(K − Kᵀ).
Медленные положительные моды (наибольшие λ): подгонка плоской волной e^{i(ωt − k·x)} — поиск по ω и k (|k| и 13 направлений);
проверка ω = |k| (m = 0) и ω = √(m² + k²) (m = 1); знак частоты положительных мод."""
import os, sys, math, time, numpy as np
from scipy.linalg import eigh
sys.argv = sys.argv[:1]
from gold4 import points_in_box, r_for_density
rho, H = float(os.environ.get('RHO', 4.0)), float(os.environ.get('H', 10.0)); hh = H / 2
P = points_in_box([(-hh, hh)] + [(-hh, hh)] * 3, r_for_density(rho)); P = P[np.abs(P[:, 0]) + np.linalg.norm(P[:, 1:], axis=1) <= hh]
P = P[np.argsort(P[:, 0])]; n = len(P); T0 = time.time()
d = P[None, :, :] - P[:, None, :]; C = ((d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)).astype(np.float32); del d
L = (C > 0) & ((C @ C) == 0); del C
print(f'ромб высоты {H}, ρ = {rho}: событий {n}; связей {int(L.sum())} ({L.sum() / n:.1f} на событие); {time.time() - T0:.0f} с'); sys.stdout.flush()
dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]], float)
dirs /= np.linalg.norm(dirs, axis=1)[:, None]
kmag = np.linspace(0, 2.4, 25); oms = np.linspace(-3.0, 3.0, 241)
def fit(v):
    best = (0, 0, 0)
    tt = P[:, 0]; X = P[:, 1:]
    Et = np.exp(1j * np.outer(oms, tt))                                         # (ω, событие)
    for di, dvec in enumerate(dirs):
        proj = X @ dvec
        for km in (kmag if di == 0 else kmag[1:]):                              # k = 0 — один раз
            w = v * np.exp(-1j * km * proj)                                       # снимаем пространственную фазу
            z = np.abs(Et.conj() @ w)                                             # по всем ω сразу
            i = int(np.argmax(z))
            if z[i] > best[0]: best = (z[i], oms[i], km)
    return best[1], best[2], best[0] / math.sqrt(n * (np.abs(v) ** 2).sum())
for m in (0.0, 1.0):
    Phi = (math.sqrt(rho) / (2 * math.pi * math.sqrt(6))) * L.astype(float); b = -m * m / rho
    K = np.linalg.solve((np.eye(n) - b * Phi).T, Phi.T).T
    lam, V = eigh(1j * (K - K.T)); o = np.argsort(-lam); lam, V = lam[o], V[:, o]
    tol = 1e-9 * np.abs(lam).max(); lp, ln = np.sort(lam[lam > tol]), np.sort(-lam[lam < -tol]); sym = np.abs(lp - ln).max() if len(lp) == len(ln) else float('nan')
    rows = [fit(V[:, i]) for i in range(12)]
    ok = np.mean([abs(abs(w) - math.sqrt(m * m + k * k)) < 0.2 for w, k, _ in rows]); pos = np.mean([w > 0 for w, k, _ in rows])
    print(f'm = {m}: положительных мод {(lam > tol).sum()}, нулевых {(np.abs(lam) <= tol).sum()}, симметрия спектра ±: {sym:.1e}; 12 медленных мод: |ω| = √(m² + k²) (±0.2) у {ok:.2f}, ω > 0 у {pos:.2f}')
    print('   (ω, |k|, качество): ' + '  '.join(f'({w:+.2f}, {k:.1f}, {q:.2f})' for w, k, q in rows))
    sys.stdout.flush()
