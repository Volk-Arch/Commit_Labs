#!/usr/bin/env python3
"""МАССИВНОЕ ПОЛЕ НА ЗОЛОТЕ: часы пакета покоя и норма Соркина–Джонстона без срезки мод.

Правило массивного: пропагатор Джонстона K = Φ(I − bΦ)⁻¹, Φ = ½C, b = −m²/ρ (1+1). Поле от источника f: φ = Kᵀf.
(1) ЧАСЫ: источник — однородная полоса покоя (|t − t₀| < 0.45, |x| < 5). В непрерывном пределе отклик в центре
    φ(t) ∝ sin(m(t − t₀))/m — частота ровно m (энергия покоя). Меряем частоту подгонкой и сравниваем с m.
(2) НОРМА: iΔ = i(K − Kᵀ), W — положительная часть (вакуум SJ). Вероятность найти состояние на срезе толщины 1
    (как в sj.py): P_S. Без срезки мод в посыпке P_S падала до 0.1–0.5; со срезкой ААС (λ > √N/4π) была 1.000.
    Золото: нужна ли срезка? Контроль — посыпка Пуассона."""
import sys, math, numpy as np
from scipy.linalg import eigh
from scipy.optimize import curve_fit
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from momentum import poisson_world
from sj import slice_prob
sys.argv = _a
rho, Lw = 4.0, 12.0
worlds = [('золото', CH.sym_world(rho, Lw).X), ('Пуассон', poisson_world(rho, Lw, np.random.default_rng(3)))]
for name, X in worlds:
    n = len(X); d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float)
    t0 = -8.0; band = np.nonzero((np.abs(X[:, 0] - t0) < 0.45) & (np.abs(X[:, 1]) < 5))[0]
    f = np.zeros(n); f[band] = 1.0
    print(f'{name}: событий {n}; источник покоя — {len(band)} событий')
    for m in (0.0, 0.5, 1.0, 1.5):
        b = -m * m / rho; Phi = 0.5 * C
        K = np.linalg.solve(np.eye(n) - b * Phi.T, Phi.T).T
        phi = K.T @ f
        cen = np.nonzero((np.abs(X[:, 1]) < 1.0) & (X[:, 0] > t0 + 0.6) & (X[:, 0] < t0 + 9))[0]
        tt = X[cen, 0] - t0; yy = phi[cen]
        if m > 0:
            best = None
            for w0 in np.linspace(0.1, 2.5, 49):
                try:
                    p, _ = curve_fit(lambda t, A, w, c: A * np.sin(w * t + c), tt, yy, p0=(yy.std() * 1.4, w0, 0.0), maxfev=4000)
                    r = np.mean((A_ := p[0] * np.sin(p[1] * tt + p[2])) - yy) ** 2
                    r = np.mean((p[0] * np.sin(p[1] * tt + p[2]) - yy) ** 2)
                    if best is None or r < best[0]: best = (r, abs(p[1]))
                except Exception: pass
            res = 1 - best[0] / yy.var(); freq = best[1]
            clock = f'частота центра {freq:.3f} (m = {m}; объяснено {res:.3f})'
        else:
            clock = f'без массы: φ в центре растёт линейно? наклон {np.polyfit(tt, yy, 1)[0]:.3f}'
        # SJ
        iD = 1j * (K - K.T); lam, V = eigh(iD); pos = lam > 0
        aas = math.sqrt(n) / (4 * math.pi)
        out = []
        for label, keep in (('все моды', pos), ('ААС', lam > aas)):
            Wm = (V[:, keep] * lam[keep]) @ V[:, keep].conj().T
            Ps = []
            for ts in (t0 + 1.5, t0 + 4, t0 + 7, t0 + 10):
                S = np.nonzero(np.abs(X[:, 0] - ts) < 0.5)[0]
                P, dens, nk = slice_prob(Wm, f.astype(complex), S); Ps.append(P)
            out.append(f'{label} ({keep.sum()} мод): P_S {" ".join(f"{p:.3f}" for p in Ps)}')
        print(f'  m = {m}: {clock}; SJ — ' + '; '.join(out)); sys.stdout.flush()
