#!/usr/bin/env python3
"""Облако с НАСТОЯЩИМ распределением пакета: x — из |ψ|² на срезе t₀ + 0.5, импульсы — из |Фурье ψ|² на том же срезе.
Сравнение центра по всему срезу: свободная скорость (импульс k ⇒ физический −k) и сдвиг в однородном поле qE = ±0.042."""
import numpy as np, sys
import chargeforce as CF
from corner import dense, K_of
t, x, X = CF.t, CF.x, CF.X; t0, x0 = -6.0, 1.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
band = np.abs(t - t0) < 0.45
def Wmat(P, dU):
    Phi, B = dense(X, P, dU, CF.m, CF.rho); K = K_of(Phi, B)
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    return (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
def centers(psi): return np.array([(lambda S: (np.abs(psi[S]) ** 2 * x[S]).sum() / (np.abs(psi[S]) ** 2).sum())(np.abs(t - (t0 + s)) < 0.5) for s in steps])
def cloud_from(psi, F, N=200000, rng=np.random.default_rng(2), dt=0.005):
    S = np.abs(t - (t0 + 0.5)) < 0.25; xs, ps = x[S], psi[S]; w = np.abs(ps) ** 2; w /= w.sum()
    pg = np.linspace(-6, 6, 1201); A = np.array([(ps * np.exp(-1j * k * xs)).sum() for k in pg]); Pk = np.abs(A) ** 2; Pk /= Pk.sum()
    xx = rng.choice(xs, N, p=w) + 0.05 * rng.standard_normal(N); pp = -rng.choice(pg, N, p=Pk)     # физический импульс = −k
    out = {}; T = 0.5
    for k in range(int(8 / dt) + 1):
        tt = 0.5 + k * dt
        for s in steps:
            if abs(tt - s) < dt / 2: out[s] = xx.mean()
        pp += F * dt; xx += pp / np.sqrt(1 + pp * pp) * dt
    return np.array([out[s] for s in steps]), np.sqrt((Pk * pg ** 2).sum()), (Pk * np.abs(pg)).sum()
W0 = Wmat(lambda s: 0 * s, lambda s: 0 * s)
psi0 = W0.T @ np.where(band, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex)
c0, prms, pabs = cloud_from(psi0, 0.0)
print(f'пакет покоя: импульсы на кристалле — rms {prms:.2f}, ⟨|p|⟩ {pabs:.2f} (гаусс-оценка была σ_p 0.45–0.59) — есть быстрые хвосты')
for k in (0.3, 0.6, 1.0):
    psi = W0.T @ np.where(band, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)) * np.exp(1j * k * x), 0)
    ck, _, _ = cloud_from(psi, 0.0); cc = centers(psi)
    print(f'k = {k}: скорость центра — кристалл {np.polyfit(steps, cc, 1)[0]:+.3f}, облако с тем же распределением {np.polyfit(steps, ck, 1)[0]:+.3f}'); sys.stdout.flush()
res = {}
for q in (0.1, -0.1):
    Wq = Wmat(lambda s, q=q: -q * 0.42 * s * s / 2, lambda s, q=q: -q * 0.42 * np.ones_like(s))
    res[q] = centers(Wq.T @ np.where(band, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex))
cF, _, _ = cloud_from(psi0, 0.042)
print('однородное поле: кристалл (по срезу) нечётная ' + ' '.join(f'{v:+.3f}' for v in (res[0.1] - res[-0.1]) / 2) + ';  облако с распределением пакета ' + ' '.join(f'{v:+.3f}' for v in cF - c0))
