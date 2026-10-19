#!/usr/bin/env python3
"""ЧАСТОТА У СВЕТА И СОХРАНЕНИЕ ЭНЕРГИИ ПРИ РАСПАДЕ (золото 1+1, всё из порядка).

Свет — безмассовое поле Джонстона (m = 0), массивное — то же правило с m. «Положительная частота» (частица, а не
античастица) — положительная часть iΔ = i(K − Kᵀ) (вакуум Соркина–Джонстона): моды v_i с λ_i > 0.
Массивная частица в покое: положительночастотная часть источника-полосы покоя, u = Σ_{λ>0} v v† f (проекция).
Распад M → γγ (вершина φ_M χ²): амплитуда A_ij = Σ_x u(x) · conj(v_i(x)) · conj(v_j(x)) — сумма по событиям мира.
Частота и импульс моды — по лучшей плоской волне e^{−i(ωt − kx)} (подгонка по сетке).
Проверка закона сохранения: вес |A_ij|² должен сидеть у ω_i + ω_j ≈ ω_M (энергия) и k_i + k_j ≈ 0 (импульс; в покое —
один квант влево, другой вправо, по m/2). Контроли: (а) отрицательночастотная часть массивного (u*) — переход без
сохранения; (б) перемешанные события (u на случайной перестановке событий)."""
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
def prop(m):
    Phi = 0.5 * C; b = -m * m / rho
    return np.linalg.solve(np.eye(n) - b * Phi.T, Phi.T).T
def posmodes(K):
    lam, V = eigh(1j * (K - K.T)); p = lam > 0; return lam[p], V[:, p]
WG = np.linspace(-4, 4, 81); KG = np.linspace(-4, 4, 81)
E = np.exp(1j * (WG[:, None, None] * X[None, None, :, 0] - KG[None, :, None] * X[None, None, :, 1]))   # (ω, k, событие)
def wk(V):
    Z = np.abs(np.tensordot(E, V, axes=([2], [0])))           # (ω, k, мода)
    flat = Z.reshape(-1, V.shape[1]); idx = flat.argmax(0)
    return WG[idx // len(KG)], KG[idx % len(KG)], flat.max(0) / np.sqrt((np.abs(V) ** 2).sum(0) * n)
lam0, V0 = posmodes(prop(0.0))
NL = int(sys.argv[2]) if len(sys.argv) > 2 else 40
top = np.argsort(-lam0)[:NL]; V0t = V0[:, top]
w0f, k0, q0 = wk(V0t); cL = np.median(lam0[top] * np.abs(w0f)); w0 = cL / lam0[top]      # частота света: ω = c/λ (чистая)
print(f'{name}: событий {n}; мод света {len(lam0)}, берём {NL} медленных: ω = |k| у {np.mean(np.abs(np.abs(w0f) - np.abs(k0)) < 0.15):.2f}, '
      f'ω > 0 у {np.mean(w0f > 0):.2f}; λ·ω = {cL:.1f} (разброс {np.std(lam0[top] * np.abs(w0f)) / cL:.2f}); ω света до {w0.max():.2f}')
rng = np.random.default_rng(0)
for m in (1.0, 1.5, 2.0):
    lm, Vm = posmodes(prop(m)); o = np.argsort(-lm)[:60]; wm, km, qm = wk(Vm[:, o])
    rest = [i for i in range(len(o)) if abs(km[i]) < 0.15 and qm[i] > 0.6 and wm[i] > 0]
    print(f' m = {m}: массивных мод покоя (k ≈ 0) {len(rest)}; их частоты {np.round(wm[rest][:6], 2).tolist()}')
    for i in rest[:3]:
        u = Vm[:, o[i]]; wM = wm[i]
        for label, uu in (('распад', u), ('контроль: u*', u.conj()), ('контроль: перемешано', u[rng.permutation(n)])):
            A = V0t.conj().T @ (uu[:, None] * V0t.conj()); P = np.abs(A) ** 2; tot = P.sum(); P /= tot
            Ws = w0[:, None] + w0[None, :]; Ks = k0[:, None] + k0[None, :]
            Ew = (P * Ws).sum(); Sw = math.sqrt((P * (Ws - Ew) ** 2).sum()); Ek = (P * Ks).sum()
            near = (P * (np.abs(Ws - wM) < 0.25)).sum(); opp = (P * (np.sign(k0)[:, None] * np.sign(k0)[None, :] < 0)).sum()
            print(f'   мода ω_M = {wM:.2f}, {label:22s}: ω₁ + ω₂ = {Ew:.2f} ± {Sw:.2f}; доля у ω_M ± 0.25: {near:.2f}; k₁ + k₂ = {Ek:+.2f}; '
                  f'«влево + вправо» {opp:.2f}; Σ|A|² {tot:.2e}')
            sys.stdout.flush()
