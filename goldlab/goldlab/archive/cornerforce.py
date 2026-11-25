#!/usr/bin/env python3
"""Сила между зарядами со связью «уголок + вставка» (`corner.py`): V-образное поле заряда в Xc = −3, E = 0.42, ромб 16."""
import numpy as np, sys
import chargeforce as CF
from corner import dense, K_of
t, x, n, X = CF.t, CF.x, CF.n, CF.X
E, Xc, x0, t0 = 0.420, -3.0, 1.0, -6.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
def packet(q, kind):
    if kind == 'V':
        P = lambda s: -q * E * (s - Xc) * np.abs(s - Xc) / 2; dU = lambda s: -q * E * np.sign(s - Xc)
    else:
        P = lambda s: -q * E * s * s / 2; dU = lambda s: -q * E * np.ones_like(s)
    Phi, B = dense(X, P, dU, CF.m, CF.rho); K = K_of(Phi, B)
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
    f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex)
    return W.T @ f
for kind, cl in (('V', '+0.061 +0.247 +0.552 +0.966'), ('однородное', '+0.062 +0.248 +0.556 +0.983')):
    base = CF.centers(packet(0.0, kind), t0, steps)
    d = {q: CF.centers(packet(q, kind), t0, steps) - base for q in (0.1, -0.1)}
    print(f'{kind}: одноим. ' + ' '.join(f'{v:+.3f}' for v in d[0.1]) + ' | разноим. ' + ' '.join(f'{v:+.3f}' for v in d[-0.1])
          + ' | нечётная ' + ' '.join(f'{v:+.3f}' for v in (d[0.1] - d[-0.1]) / 2) + ' | чётная ' + ' '.join(f'{v:+.3f}' for v in (d[0.1] + d[-0.1]) / 2) + f'   (облако: {cl})')
    sys.stdout.flush()
print('прежняя схема (прямая нить, точный интеграл): V — нечётная +0.131 +0.247 +0.384 +0.834; однородное +0.134 +0.282 +0.425 +0.876')
