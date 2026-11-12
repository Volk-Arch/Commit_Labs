#!/usr/bin/env python3
"""ИМПУЛЬС ПРИ РАСПАДЕ В БАЗИСЕ БЕГУЩИХ ВОЛН (золото 1+1, ρ = 4, Lw = 12).
Каждая мода SJ в ромбе — смесь левой и правой волны, поэтому проецируем на бегущие волны: v̂(k) = Σ_x v(x) e^{i(|k|t − kx)}
(k > 0 — вправо, k < 0 — влево, ω = |k|). Двухфотонная амплитуда распада в бегущих волнах: Ψ(k₁, k₂) = Σ_ij A_ij v̂_i(k₁) v̂_j(k₂),
A_ij = Σ_x u_M v_i* v_j*. Закон сохранения при распаде в покое: k₁ + k₂ = 0 (влево + вправо), |k₁| + |k₂| = ω_M."""
import sys, math, numpy as np
from scipy.linalg import eigh
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from momentum import poisson_world
sys.argv = _a
rho, Lw = 4.0, 12.0
name = sys.argv[1] if len(sys.argv) > 1 else 'золото'
X = CH.sym_world(rho, Lw).X if name == 'золото' else poisson_world(rho, Lw, np.random.default_rng(3))
n = len(X); d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)
def prop(m): Phi = 0.5 * C; return np.linalg.solve(np.eye(n) - (-m * m / rho) * Phi.T, Phi.T).T
def posmodes(K): lam, V = eigh(1j * (K - K.T)); o = np.argsort(-lam); lam, V = lam[o], V[:, o]; p = lam > 0; return lam[p], V[:, p]
lam0, V0 = posmodes(prop(0.0)); V0t = V0[:, :40]
kg = np.concatenate([-np.linspace(0.1, 3.0, 30)[::-1], np.linspace(0.1, 3.0, 30)])
F = np.exp(1j * (np.abs(kg)[:, None] * X[None, :, 0] - kg[:, None] * X[None, :, 1]))      # (k, событие)
Fv = F @ V0t                                                                               # v̂_i(k)
WG = np.linspace(0.05, 4, 80)
def wk(v):
    Z = np.abs(np.exp(1j * (WG[:, None, None] * X[None, None, :, 0] - np.array([-1, 0, 1])[None, :, None] * WG[:, None, None] * 0 - 0 * X[None, None, :, 1])) @ v)
    return WG[np.unravel_index(Z.argmax(), Z.shape)[0]]
rng = np.random.default_rng(0)
for m in (1.0, 1.5):
    lm, Vm = posmodes(prop(m))
    # мода покоя: с наибольшим перекрытием с e^{−iωt} при k = 0 (однородная по x) среди 60 медленных
    best = None
    for i in range(60):
        v = Vm[:, i]; z = np.abs(np.exp(1j * WG[:, None] * X[None, :, 0]) @ v) / math.sqrt(n * (np.abs(v) ** 2).sum())
        if best is None or z.max() > best[0]: best = (z.max(), i, WG[z.argmax()])
    q, iM, wM = best; u = Vm[:, iM]
    for label, uu in (('распад', u), ('контроль: u*', u.conj()), ('контроль: перемешано', u[rng.permutation(n)])):
        A = V0t.conj().T @ (uu[:, None] * V0t.conj())
        Psi = Fv @ A @ Fv.T; P = np.abs(Psi) ** 2; P /= P.sum()
        K1, K2 = np.meshgrid(kg, kg, indexing='ij')
        opp = P[np.sign(K1) != np.sign(K2)].sum(); mom = (P * np.abs(K1 + K2)).sum()
        en = P[np.abs(np.abs(K1) + np.abs(K2) - wM) < 0.3].sum(); back = P[(np.abs(K1 + K2) < 0.3) & (np.abs(np.abs(K1) + np.abs(K2) - wM) < 0.3)].sum()
        print(f'{name} m = {m} (мода покоя ω_M ≈ {wM:.2f}, качество {q:.2f}) {label:22s}: «влево + вправо» {opp:.2f}; ⟨|k₁ + k₂|⟩ = {mom:.2f}; '
              f'|k₁| + |k₂| = ω_M ± 0.3: {en:.2f}; оба закона сразу: {back:.2f}')
        sys.stdout.flush()
