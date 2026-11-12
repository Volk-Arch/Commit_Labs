#!/usr/bin/env python3
"""ЗАКОН ДИСПЕРСИИ МАССИВНОГО КВАНТА НА ЗОЛОТОМ КРИСТАЛЛЕ (запаздывающий пропагатор Джонстона, без SJ, без пакетов).
Источник — широкая полоса g(x) = e^{−x²/2σ²}·e^{ikx}, σ = 6; отклик проецируется на тот же профиль; частота — пик спектра.
Если E(k)² − k² одинаково при всех k — инертная масса совпадает с массой покоя (буст-инвариантность)."""
import os, sys, math, numpy as np
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
from corner import respond
rho, Lw = 4.0, float(os.environ.get('LW', 36)); ts = -Lw + 12
X = CH.sym_world(rho, Lw).X; X = X[np.argsort(X[:, 0], kind='stable')]; t, x = X[:, 0], X[:, 1]
om = np.linspace(0.3, 3.0, 2701)
zero = lambda s: 0 * s
print(f'ромб {Lw}: событий {len(X)}')
for m in (1.0, 0.5):
    rows = []
    for k in (0.0, 0.5, 1.0, 1.5):
        g = lambda s, k=k: np.exp(-s * s / 72) * np.exp(1j * k * s)
        f = np.where(np.abs(t - ts) < 0.45, g(x), 0)
        phi = respond(X, zero, zero, m, rho, f)
        sel = (t > ts + 2) & (t < Lw - 10) & (np.abs(x) < 10); tt = t[sel]; s = np.conj(g(x[sel])) * phi[sel]
        u = (tt - tt.min()) / np.ptp(tt); win = np.sin(np.pi * u) ** 2
        P = np.array([abs((win * s * np.exp(-1j * w * tt)).sum()) ** 2 for w in om]); i = int(np.argmax(P))
        a_, b_, c_ = P[i - 1], P[i], P[i + 1]; E = om[i] + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) * (om[1] - om[0])
        rows.append((k, E)); sys.stdout.flush()
    print(f'm = {m}: ' + '; '.join(f'k = {k}: E = {E:.4f} (КГ {math.sqrt(m * m + k * k):.4f}), √(E² − k²) = {math.sqrt(max(E * E - k * k, 0)):.4f}' for k, E in rows))
