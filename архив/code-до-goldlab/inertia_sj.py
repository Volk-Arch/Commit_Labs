#!/usr/bin/env python3
"""ОТКУДА НЕДОБОР УСКОРЕНИЯ ~20 %: (а) скорость свободного пакета SJ с импульсом k против КГ-облака; (б) центр в окне вокруг
пакета против центра по всему срезу (хвосты); доля |ψ|² вдали от пакета."""
import numpy as np, sys
import chargeforce as CF
from corner import dense, K_of
t, x, n, X = CF.t, CF.x, CF.n, CF.X; t0, x0 = -6.0, 1.0; steps = np.array([2.0, 4.0, 6.0, 8.0])
def Wmat(P, dU):
    Phi, B = dense(X, P, dU, CF.m, CF.rho); K = K_of(Phi, B)
    lam, V = np.linalg.eigh(1j * (K - K.conj().T)); pos = lam > 0
    return (V[:, pos] * lam[pos]) @ V[:, pos].conj().T
def stats(psi, win=None):
    out = []
    for s in steps:
        S = np.abs(t - (t0 + s)) < 0.5; p = np.abs(psi[S]) ** 2; xs = x[S]
        tot = p.sum(); mu = (p * xs).sum() / tot
        if win is not None:
            w = np.abs(xs - win(s)) < 4.5; out.append(((p[w] * xs[w]).sum() / p[w].sum(), 1 - p[w].sum() / tot, mu))
        else: out.append((mu, 0, mu))
    return np.array(out)
W0 = Wmat(lambda s: 0 * s, lambda s: 0 * s)
band = np.abs(t - t0) < 0.45
print('(а) свободный пакет с импульсом k: скорость центра (окно ±4.5 вокруг облака) против КГ-облака (σ_p 0.45)')
rng = np.random.default_rng(1)
for k in (0.3, 0.6, 1.0):
    f = np.where(band, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)) * np.exp(1j * k * x), 0)
    psi = W0.T @ f
    p = k + 0.45 * rng.standard_normal(200000); vcl = np.mean(p / np.sqrt(1 + p * p))
    st = stats(psi, win=lambda s: x0 + vcl * s)
    v_win = np.polyfit(steps, st[:, 0], 1)[0]; v_all = np.polyfit(steps, st[:, 2], 1)[0]
    print(f'   k = {k}: v окно {v_win:.3f}, v весь срез {v_all:.3f}; облако {vcl:.3f}; доля |ψ|² вне окна ' + ' '.join(f'{v:.2f}' for v in st[:, 1]))
    sys.stdout.flush()
print('(б) сила: однородное поле qE = ±0.042, центр по окну против по срезу (облако откалибр.: +0.072 +0.278 +0.617 +1.086)')
res = {}
for q in (0.1, -0.1, 0.0):
    Wq = Wmat(lambda s, q=q: -q * 0.42 * s * s / 2, lambda s, q=q: -q * 0.42 * np.ones_like(s))
    psi = Wq.T @ np.where(band, np.exp(-(x - x0) ** 2 / (2 * 1.2 ** 2)), 0).astype(complex)
    res[q] = stats(psi, win=lambda s, q=q: x0 + np.sign(q) * 0.5 * 0.042 * s * s * 0.8)
for j, name in ((0, 'окно'), (2, 'весь срез')):
    odd = (res[0.1][:, j] - res[-0.1][:, j]) / 2
    print(f'   {name}: нечётная ' + ' '.join(f'{v:+.3f}' for v in odd))
print('   доля |ψ|² вне окна (q = 0): ' + ' '.join(f'{v:.2f}' for v in res[0.0][:, 1]))
