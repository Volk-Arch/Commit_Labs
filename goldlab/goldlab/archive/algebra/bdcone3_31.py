"""Д2в: даёт ли знакопеременная сумма Бенинкасы — Доукера локальное ядро золотого дефекта (журнал `track31-doc` §124).
Для общих событий плоского и дефектного мира ΔB(e) = ℓ²B·1 с дефектом − без; события вырезанного клина входят в плоское действие со своим B·1 минус средний фон c₀.
ΔS(R) = Σ_{r<R} ΔB − Σ_{клин, r<R}(B·1 − c₀). Локальное ядро ⟺ ΔS(R) выходит на постоянную; континуум: |ΔS| = η₀ = 1.061 (дефект k бустов — k·η₀)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bdcone31 import events, relation, bd_profile, ETA0
from bd2_31 import measure, weights
if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '4')); L = float(os.environ.get('L', '18')); ns = int(os.environ.get('NS', '4'))
    V, K, NA, H = measure('crystal', rho, 20.0, 3); cC, aC, l2C, _ = weights(V, K, NA, H); normC = 2 * rho / l2C
    edges = [2, 4, 6, 8, 10]
    for kind, (c, a, norm) in (('poisson', ([1., -2., 1.], -0.5, 4 * rho)), ('crystal', (cC, aC, normC))):
        for k in (1, 2):
            rows = []
            for s in (range(ns) if kind == 'poisson' else [0]):
                Xf = events(kind, rho, L, 50 + s, 0); Bf = bd_profile(Xf, relation(Xf, 0), rho, c, a, norm)
                X = events(kind, rho, L, 50 + s, k); Bd = bd_profile(X, relation(X, k), rho, c, a, norm)
                key = {tuple(np.round(p, 9)): i for i, p in enumerate(Xf)}; idx = np.array([key.get(tuple(np.round(p, 9)), -1) for p in X])
                common = idx >= 0; inW = np.ones(len(Xf), bool); inW[idx[common]] = False
                rf = np.hypot(Xf[:, 0], Xf[:, 1]); rd = np.hypot(X[:, 0], X[:, 1]); c0 = Bf[(rf < 8)].mean()
                rows.append([(Bd[common & (rd < R)] - Bf[idx[common & (rd < R)]]).sum() - (Bf[inW & (rf < R)] - c0).sum() for R in edges] + [c0, (Bf[rf < 8]).std()])
            rows = np.array(rows); m = rows.mean(0); e = rows.std(0) / math.sqrt(len(rows))
            print('Д2в. %s, ρ = %g, L = %g, дефицит %dη₀: ΔS(R) при R = %s: %s; фон c₀ = %.3f, разброс B·1 по событиям %.2f; континуум %.2f   %.0f с'
                  % ('посев' if kind == 'poisson' else 'кристалл', rho, L, k, ' '.join(str(x) for x in edges), ' '.join('%+.2f±%.2f' % (mm, ee) for mm, ee in zip(m[:-2], e[:-2])), m[-2], m[-1], k * ETA0, time.time() - T0), flush=True)
