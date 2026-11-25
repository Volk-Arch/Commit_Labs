#!/usr/bin/env python3
"""«Атом» 1+1 заново, с точной фазой прыжка (гладкий V = F|x|, F = 0.5·0.236 как в atom1d.py; ромб 20)."""
import os, sys, math, numpy as np
os.environ['LW'] = '20'
import chargeforce as CF
t, x, C, n = CF.t, CF.x, CF.C, CF.n
E, d, t0 = 0.236, 1.5, -9.0; steps = np.arange(1.0, 17.5, 1.0)
ui, uj = x[:, None], x[None, :]; dT = t[None, :] - t[:, None]; same = ui * uj >= 0
with np.errstate(divide='ignore', invalid='ignore'):
    mabs = np.where(same, 0.5 * np.abs(ui + uj), (ui ** 2 + uj ** 2) / (2 * np.abs(uj - ui)))
def run(q):
    U = np.exp(+1j * q * (-E * mabs) * dT); Phi = 0.5 * C * U; b = -CF.m ** 2 / CF.rho
    K = np.linalg.solve((np.eye(n) - b * Phi).T, Phi.T).T
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    W = (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
    f = np.where(np.abs(t - t0) < 0.45, np.exp(-(x - d) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex); psi = W.T @ f
    rows = []
    for s in steps:
        S = np.abs(t - (t0 + s)) < 0.5; p = np.abs(psi[S]) ** 2; p /= p.sum()
        rows.append(((p * x[S]).sum(), (p * np.abs(x[S])).sum(), p[np.abs(x[S]) < 4].sum()))
    return np.array(rows)
F = 0.5 * E; ts_ = math.sqrt((1 + F * d) ** 2 - 1) / F
print(f'ромб 20, событий {n}; F = {F:.3f}; классика: переход через ядро t* = {ts_:.1f}, разворот 2t* = {2 * ts_:.1f}, период {4 * ts_:.1f}')
print('t − t₀            ' + ' '.join(f'{s:5.0f}' for s in steps))
for q, lab in ((-0.5, 'разноимённые'), (0.0, 'без заряда'), (0.5, 'одноимённые')):
    r = run(q)
    print(f'{lab}: ⟨x⟩      ' + ' '.join(f'{v:+5.2f}' for v in r[:, 0]))
    print(f'   P(|x|<4)       ' + ' '.join(f'{v:5.2f}' for v in r[:, 2])); sys.stdout.flush()
