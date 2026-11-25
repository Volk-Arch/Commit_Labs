#!/usr/bin/env python3
"""Калибровка классического облака по фактическому расплыванию свободного пакета на кристалле (q = 0)."""
import numpy as np, chargeforce as CF
t, x = CF.t, CF.x; t0, x0 = -6.0, 1.0
psi = CF.packet(np.zeros(CF.n), 0.0, x0, t0)
W = []
for s in (0.5, 2.0, 4.0, 6.0, 8.0):
    S = np.abs(t - (t0 + s)) < 0.5; p = np.abs(psi[S]) ** 2; p /= p.sum(); mu = (p * x[S]).sum()
    W.append(np.sqrt((p * (x[S] - mu) ** 2).sum()))
print('ширина свободного пакета на кристалле при t − t₀ = 0.5 2 4 6 8: ' + ' '.join(f'{w:.2f}' for w in W))
rng = np.random.default_rng(0); N = 300000
def cloud(sx, sp, F, T=8.0, dt=0.005):
    xx = x0 + sx * rng.standard_normal(N); p = sp * rng.standard_normal(N); out = {}; wid = {}
    for k in range(int(T / dt) + 1):
        tt = k * dt
        for s in (0.5, 2, 4, 6, 8):
            if abs(tt - s) < dt / 2: out[s] = xx.mean(); wid[s] = xx.std()
        p += F * dt; xx += p / np.sqrt(1 + p * p) * dt
    return out, wid
best = None
for sp in np.linspace(0.3, 2.0, 35):
    _, wid = cloud(W[0], sp, 0.0)
    err = sum((wid[s] - w) ** 2 for s, w in zip((2, 4, 6, 8), W[1:]))
    if best is None or err < best[0]: best = (err, sp, wid)
_, sp, wid = best
print(f'облако с σ_p = {sp:.2f} (вместо 0.59) повторяет ширину: ' + ' '.join(f'{wid[s]:.2f}' for s in (0.5, 2, 4, 6, 8)))
F = 0.1 * 0.42
o1, _ = cloud(W[0], sp, F); o0, _ = cloud(W[0], sp, 0.0)
print('откалиброванное облако, сдвиг центра при qE = 0.042: ' + ' '.join(f'{o1[s] - o0[s]:+.3f}' for s in (2, 4, 6, 8)))
print('кристалл: точный интеграл V 0.834, однородное 0.876; уголок V 0.870, однородное 0.797 (при t − t₀ = 8)')
