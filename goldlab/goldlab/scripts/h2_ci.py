"""Непрерывный эталон H₂ в 1+1 тем же смыслом, что машина кристалла: Дирак 1+1 (m = 1), ядра — потенциал F·Σ|x − x_j| (F = e²/2), отталкивание электронов −(e²/2)|x₁ − x₂|,
КВ в базисе положительных локализованных орбиталей Дирака (как fermions.pair_vector). Синглет — симметричное по координатам основное, триплет — антисимметричное."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np, os
e2 = float(os.environ.get('E2', '0.2')); m = 1.0; be = e2 / 2; Fn = e2 / 2
N_, Lg = 512, 64.0; xg = (np.arange(N_) - N_ / 2) * (Lg / N_); hh = Lg / N_; kf = 2 * np.pi * np.fft.fftfreq(N_, d=hh)
Dm = np.real_if_close(np.fft.ifft(1j * kf[:, None] * np.fft.fft(np.eye(N_), axis=0), axis=0))
def orbitals(V, nb=24):
    ev, vec = np.linalg.eigh(np.block([[-1j * Dm + np.diag(V), m * np.eye(N_)], [m * np.eye(N_), 1j * Dm + np.diag(V)]]))
    loc = lambda i: (np.abs(vec[:N_, i]) ** 2 + np.abs(vec[N_:, i]) ** 2) @ xg ** 2
    pos = [i for i in np.argsort(ev) if ev[i] > 0.5 * m and loc(i) < 150][:nb]; return ev[pos], vec[:N_, pos], vec[N_:, pos]
def ci(V):
    E, u, v = orbitals(V); nb = len(E)
    T = (np.einsum('xi,xj->ijx', np.conj(u), u) + np.einsum('xi,xj->ijx', np.conj(v), v)).reshape(nb * nb, N_)
    M2 = (T @ (-be * np.abs(xg[:, None] - xg[None])) @ T.T).reshape(nb, nb, nb, nb).transpose(0, 2, 1, 3).reshape(nb * nb, nb * nb); out = {}
    for sgn in (1, -1):
        pairs = [(i, j) for i in range(nb) for j in range(i + (1 if sgn < 0 else 0), nb)]; B = np.zeros((len(pairs), nb, nb))
        for p, (i, j) in enumerate(pairs):
            B[p, i, j] += 1; B[p, j, i] += sgn; B[p] /= np.linalg.norm(B[p])
        B = B.reshape(len(pairs), nb * nb); wv = np.linalg.eigvalsh(np.diag([E[i] + E[j] for i, j in pairs]) + np.real(B @ M2 @ B.T)); out[sgn] = wv[0]
    return E, out
EH = orbitals(Fn * np.abs(xg))[0][0]
print('Дирак 1+1, e² = %.2f: атом H %.4f, 2E_H = %.4f' % (e2, EH, 2 * EH))
for R in [float(v) for v in os.environ.get('RS', '0.5,1,1.5,2,2.5,3,4,6,8').split(',')]:
    E, out = ci(Fn * (np.abs(xg - R / 2) + np.abs(xg + R / 2))); Vnn = -be * R
    print('R = %.1f: σg = %.4f, σu = %.4f; синглет %.4f, триплет %.4f; E(R) − 2E_H: синглет %+.4f, триплет %+.4f' % (R, E[0], E[1], out[1], out[-1], out[1] + Vnn - 2 * EH, out[-1] + Vnn - 2 * EH), flush=True)
