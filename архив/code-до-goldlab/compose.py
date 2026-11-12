#!/usr/bin/env python3
"""ПРОВЕРКА ТОЖДЕСТВА, НА КОТОРОМ СТОИТ НОРМИРОВКА ВЕРШИНЫ ПАРЫ.
Для ветви частицы КГ: свёртка по одновременному уровню ∫dx_z G(x, z)G(z, y) ≈ (−i/2m)·G(x, y) (нерелятивистски).
На кристалле: R = Σ_{z на уровне} G_F(i → z)G_F(z → j)/λ_z  против  G_F(i → j); λ_z = ρ·Δt_уровня. Ждём R/G ≈ −i/(2m)."""
import os, sys, numpy as np
os.environ.setdefault('LW', '16')
import twopropF as TF, twoprop as TP
t, x, n = TP.t, TP.x, TP.n
for m in (1.0, 0.6):
    G = TF.GF(m); lv = np.unique(np.round(t, 9)); mid = lv[np.argmin(np.abs(lv - 0.0))]
    Z = np.nonzero(np.abs(t - mid) < 1e-9)[0]; lamZ = TP.lam_ev[Z]
    I = np.nonzero((np.abs(t + 4) < 0.5) & (np.abs(x) < 2))[0]; J = np.nonzero((np.abs(t - 4) < 0.5) & (np.abs(x) < 2))[0]
    num = (G[np.ix_(I, Z)] / lamZ[None, :]) @ G[np.ix_(Z, J)]; den = G[np.ix_(I, J)]
    r = (num.ravel() @ den.ravel().conj()) / (den.ravel() @ den.ravel().conj())
    print(f'm = {m}: уровень t = {mid:.2f} ({len(Z)} событий); пар (i, j): {len(I)}×{len(J)}; R/G = {r.real:+.3f}{r.imag:+.3f}i '
          f'(|R/G| = {abs(r):.3f}); ожидание −i/(2m) = {-1 / (2 * m):+.3f}i; отношение |R/G|·2m = {abs(r) * 2 * m:.3f}; '
          f'остаток {np.linalg.norm(num - r * den) / np.linalg.norm(num):.2f}')
