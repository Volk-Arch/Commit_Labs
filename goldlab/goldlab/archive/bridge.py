#!/usr/bin/env python3
"""МОСТ: полярные кванты приборов ↔ свет как поле Джонстона с вакуумом SJ (золото 1+1, ρ = 4, Lw = 12).

Из полярной системы (closedsym, тень-сток, без скрытых ног) строим её «запаздывающий пропагатор» по событиям:
R_P[x, y] = амплитуда в симметричной входной моде события x от излучения (симм. выходная мода) в событии y.
Затем — тот же рецепт, что для поля: iΔ_P = i(R_P − R_Pᵀ), моды с λ > 0. Сравниваем со светом Джонстона (m = 0):
  (а) форма пропагатора: корреляция R_P и K₀ = ½C по причинным парам; где сидит R_P (у конуса или внутри);
  (б) медленные моды: безмассовы ли (ω = |k|), положительна ли частота, λ·ω = const;
  (в) совпадение подпространств медленных мод (косинусы главных углов между первыми M модами двух вакуумов)."""
import sys, os, math, numpy as np
from scipy.linalg import eigh
os.environ['MATCH'] = 'нет'
_a = sys.argv; sys.argv = sys.argv[:1]
from closedsym import ClosedSym
sys.argv = _a
S = ClosedSym(rho=4.0, Lw=12.0); X = S.X; n = S.n
_, _, _, rec = S.run({k: np.eye(n)[k].astype(complex) for k in range(n)}, record=set(range(n)))
RP = np.array([rec[x] for x in range(n)]).real          # RP[x, y]
d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)   # C[y, x] = 1 если y ≺ x
K0 = 0.5 * C.T                                            # K0[x, y] — поле Джонстона m = 0 (½ внутри конуса)
caus = C.T > 0
tau = np.sqrt(np.maximum(d[..., 0] ** 2 - d[..., 1] ** 2, 0)).T; dt = np.abs(d[..., 0]).T
r = float('nan')
near = caus & (tau < 0.3 * dt); inner = caus & (tau > 0.7 * dt)
print(f'(а) причинных пар {caus.sum()}; вне конуса R_P max {np.abs(RP[~caus & ~np.eye(n, dtype=bool)]).max():.1e}; '
      f'|R_P|² у конуса (τ < 0.3Δt) / внутри (τ > 0.7Δt) на пару: {np.mean(RP[near] ** 2):.2e} / {np.mean(RP[inner] ** 2):.2e}')
WG = np.linspace(0.05, 5, 100)
def wk(v):
    best = (0, 0, 0)
    for w in WG:
        for k in (-w, w, 0.0):
            z = abs(np.sum(v * np.exp(1j * (w * X[:, 0] - k * X[:, 1]))))
            if z > best[0]: best = (z, w, k)
    zn = best[0] / math.sqrt(n * (np.abs(v) ** 2).sum()); return best[1], best[2], zn
out = {}
for name, R in (('полярный', RP.T), ('Джонстон m=0', K0.T)):        # ориентация как в energy.py: K[источник, поле]
    lam, V = eigh(1j * (R - R.T)); o = np.argsort(-lam); lam, V = lam[o], V[:, o]
    fits = [wk(V[:, i]) for i in range(1, 16)]
    lw = [lam[i + 1] * f[0] for i, f in enumerate(fits)]
    ml = np.mean([abs(abs(f[0]) - abs(f[1])) < 0.12 for f in fits])
    print(f'(б) {name}: положительных мод {(lam > 0).sum()}; 15 медленных: ω = |k| у {ml:.2f}; λ·ω = {np.median(lw):.1f} (разброс {np.std(lw) / np.median(lw):.2f}); '
          f'качество подгонки {np.median([f[2] for f in fits]):.2f}; ω: {" ".join(f"{f[0]:.2f}" for f in fits[:8])}')
    out[name] = V
for M in (5, 10, 20, 40):
    s = np.linalg.svd(out['полярный'][:, :M].conj().T @ out['Джонстон m=0'][:, :M], compute_uv=False)
    print(f'(в) первые {M} мод: косинусы главных углов — медиана {np.median(s):.3f}, мин {s.min():.3f}')
