#!/usr/bin/env python3
"""КЛЕЙН–ГОРДОН НА ДАЛАМБЕРТИАНЕ БЕНИНКАСЫ–ДОУКЕРА (1+1) — поле через КОРОТКИЕ связи.
(Bφ)(x) = 4ρ[−½φ(x) + Σ_{L0} φ − 2Σ_{L1} φ + Σ_{L2} φ],  L_n(x) — прошлые события y, в интервале (y, x) ровно n событий.
У этих пар ромб мал (площадь ~ (n+1)/ρ), поэтому прямая фаза Вильсона U = e^{iq∫A} на них точна при любом поле.
(B + m²)φ = J решается явно вперёд по времени: φ(x) = (J(x) − 4ρ S(x)) / (m² − 2ρ), S = Σ_n c_n Σ_{L_n} U φ.
Проверка свободной частицы: отклик на точечный источник против ½J₀(mτ) (запаздывающая функция Грина □ + m²)."""
import os, sys, math, numpy as np
from scipy.special import j0
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
class BD:
    def __init__(self, X, rho):
        o = np.argsort(X[:, 0], kind='stable'); self.X = X[o]; X = self.X; n = len(X); self.n, self.rho = n, rho
        d = X[None, :, :] - X[:, None, :]
        C = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(np.float32)          # C[y, x] = 1, если y ≺ x
        Nn = (C.T @ C.T).T if False else (C @ C)                                 # (C C)[y, x] = число z: y ≺ z ≺ x
        self.lay = []
        for j in range(n):
            ys = np.nonzero(C[:, j])[0]; k = Nn[ys, j]
            sel = k <= 2
            self.lay.append((ys[sel], np.array([1.0, -2.0, 1.0])[k[sel].astype(int)]))
        del C, Nn
    def solve(self, J, m, phase=None):
        """phase(ys, j) -> массив фаз U для пар (y → x_j); None — без поля."""
        n, rho = self.n, self.rho; phi = np.zeros(n, complex)
        for j in range(n):
            ys, c = self.lay[j]
            S = (c * phi[ys] * (phase(ys, j) if phase is not None else 1)).sum() if len(ys) else 0
            phi[j] = (J[j] - 4 * rho * S) / (m * m - 2 * rho)
        return phi
if __name__ == '__main__':
    rho, Lw = 4.0, 12.0
    W = BD(CH.sym_world(rho, Lw).X, rho); X = W.X; t, x = X[:, 0], X[:, 1]
    print(f'событий {W.n}; пар в слоях L0/L1/L2 на событие: ' + ' / '.join(f'{np.mean([(c == v).sum() for _, c in W.lay]):.2f}' for v in (1.0, -2.0)) + ' (L0+L2 / L1)')
    src = np.argmin((t + 9) ** 2 + x ** 2); J = np.zeros(W.n); J[src] = 1.0
    for m in (0.0, 0.5, 1.0, 1.5):
        phi = W.solve(J, m).real
        dt = t - t[src]; dx = x - x[src]; tau2 = dt ** 2 - dx ** 2; ins = (dt > 0) & (tau2 > 0.5)
        tau = np.sqrt(tau2[ins]); g = 0.5 * j0(m * tau)
        a = (phi[ins] @ g) / (g @ g); resid = np.sqrt(np.mean((phi[ins] - a * g) ** 2)) / np.sqrt(np.mean((a * g) ** 2))
        print(f'm = {m}: |φ| max {np.abs(phi).max():.2e} (устойчиво, если не растёт); подгонка φ = a·½J₀(mτ): a = {a:.3f}, отн. невязка {resid:.3f}')
