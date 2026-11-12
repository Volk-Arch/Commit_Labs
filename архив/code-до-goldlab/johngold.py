#!/usr/bin/env python3
"""Пропагатор Джонстона (масса одним числом) на ЗОЛОТОМ кристалле против посыпки Пуассона, 1+1.
K = Φ (I − bΦ)⁻¹, Φ = a·C (C — причинная матрица), a = 1/2, b = −m²/ρ. Непрерывный ответ: K(x, y) = ½ J₀(m τ).
У посыпки совпадение — только в среднем по засевам (флуктуация ∝ N^−0.56, johnston-doc). У золота засева нет —
насколько точен ОДИН кристалл?"""
import sys, math, numpy as np
from scipy.special import j0
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from momentum import poisson_world
sys.argv = _a
rho, Lw = 4.0, 10.0
for name, X in (('золото', CH.sym_world(rho, Lw).X), ('Пуассон', poisson_world(rho, Lw, np.random.default_rng(1)))):
    n = len(X); d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)   # C[i, j] = 1 если i ≺ j
    tau = np.sqrt(np.maximum(d[..., 0] ** 2 - d[..., 1] ** 2, 0))
    for m in (0.5, 1.0, 2.0):
        b = -m * m / rho; Phi = 0.5 * C
        K = np.linalg.solve(np.eye(n) - b * Phi.T, Phi.T).T          # K = Φ (I − bΦ)⁻¹
        mask = C > 0; mt = m * tau[mask]; Kv = K[mask]; ref = 0.5 * j0(mt)
        bins = np.linspace(0, min(mt.max(), 12), 13); rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (mt >= lo) & (mt < hi)
            if s.sum() > 20: rows.append((lo, Kv[s].mean() - ref[s].mean(), Kv[s].std()))
        err = np.sqrt(np.mean((Kv - ref) ** 2))
        print(f'{name:7s} m = {m}: событий {n}; ск. отклонение K от ½J₀(mτ) по всем парам {err:.4f}; по корзинам mτ (среднее откл. / разброс): ' +
              ' '.join(f'{lo:.0f}:{dm:+.3f}/{sd:.3f}' for lo, dm, sd in rows[::2]))
        sys.stdout.flush()
